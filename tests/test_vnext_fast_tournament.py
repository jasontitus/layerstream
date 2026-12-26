"""Pure-CPU unit tests for LayerStream vNext Fast-Ablation & Host-Lock primitives."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from layerstream import loop_lab
from layerstream.deepseek_loops import supervision
from layerstream.fast_tournament import (
    EvalProtocolSpec,
    natural_clause_stop_positions,
    should_eliminate_arm,
    stratified_trial_rows,
    summarize_flip_table,
    validate_matched_eval_protocol,
)
from layerstream.host_lock import (
    HostMemorySnapshot,
    _parse_linux_meminfo,
    _parse_macos_vm_stat,
    acquire_host_gpu_lock,
    check_memory_preflight,
    read_memory_schedule,
)


def test_host_lock_vm_stat_and_linux_meminfo_parsers_and_preflight():
    vm_txt = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                             1200000.
Pages active:                           2100000.
Pages inactive:                         1000000.
Pages speculative:                       100000.
Pages throttled:                              0.
Pages wired down:                       1500000.
Pages purgeable:                          50000.
Pages occupied by compressor:            200000.
"""
    snap = _parse_macos_vm_stat(vm_txt, 128 * (1024 ** 3), "total = 4096.00M  used = 512.00M  free = 3584.00M")
    assert snap.total_gb == pytest.approx(137.4389, rel=1e-3)
    assert snap.available_gb == pytest.approx((2350000 * 16384) / 1e9, rel=1e-4)
    assert snap.compressor_gb == pytest.approx((200000 * 16384) / 1e9, rel=1e-4)
    assert snap.swap_used_gb == pytest.approx((512.0 * 1024 * 1024) / 1e9, rel=1e-4)

    check_memory_preflight(20.0, headroom_gb=10.0, snapshot=snap)
    with pytest.raises(RuntimeError, match="Insufficient physical RAM"):
        check_memory_preflight(40.0, headroom_gb=10.0, snapshot=snap)
    with pytest.raises(RuntimeError, match="compressor pressure too high"):
        check_memory_preflight(
            10.0,
            headroom_gb=5.0,
            max_compressor_gb=20.0,
            snapshot=HostMemorySnapshot(137.4, 60.0, 45.0, 12.0),
        )

    lin = _parse_linux_meminfo("MemTotal:       65536000 kB\nMemAvailable:   48000000 kB\nSwapTotal: 8000000 kB\nSwapFree: 7000000 kB\n")
    assert lin.available_gb == pytest.approx(48.0 * 1.024, rel=1e-3)
    assert lin.swap_used_gb == pytest.approx(1.0 * 1.024, rel=1e-3)


def test_host_lock_schedule_and_gpu_lock_script(tmp_path: Path):
    fake_lock = tmp_path / "gpu-lock.sh"
    lock_state = tmp_path / "held"
    fake_lock.write_text(
        f"""#!/bin/sh
cmd="$1"
tag="$2"
if [ "$cmd" = "acquire" ]; then
  if [ -f "{lock_state}" ]; then exit 1; fi
  printf "%s" "$tag" > "{lock_state}"
  exit 0
elif [ "$cmd" = "release" ]; then
  rm -f "{lock_state}"
  exit 0
elif [ "$cmd" = "status" ]; then
  if [ -f "{lock_state}" ]; then cat "{lock_state}"; else echo "free"; fi
  exit 0
fi
""",
        encoding="utf-8",
    )
    fake_lock.chmod(0o755)
    sched = tmp_path / "schedule.json"

    with acquire_host_gpu_lock("train:unit-test", gpu_lock_sh=fake_lock, schedule_path=sched):
        assert lock_state.read_text() == "train:unit-test"
        cur = read_memory_schedule(sched)
        assert cur["sessions"]["train:unit-test"]["status"] == "active"
        with pytest.raises(RuntimeError, match="GPU lock busy"):
            with acquire_host_gpu_lock("eval:contender", gpu_lock_sh=fake_lock, schedule_path=sched):
                pass

    assert not lock_state.exists()
    assert read_memory_schedule(sched)["sessions"]["train:unit-test"]["status"] == "released"


def test_matched_eval_protocol_catches_backend_and_reasoning_budget_confounders():
    ctl = EvalProtocolSpec(
        arm_name="stock_1214_t1",
        backend="local-sushi",
        model_id="DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw",
        max_tokens=16384,
        memory_budget_gb=104,
    )
    cands = [
        EvalProtocolSpec(
            arm_name="arm_b",
            backend="local-sushi",
            model_id="DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw",
            max_tokens=16384,
            memory_budget_gb=104,
        )
    ]
    validate_matched_eval_protocol(ctl, cands)

    # Catch DeepInfra vs Local Sushi backend mismatch!
    di_ctl = EvalProtocolSpec(
        arm_name="stock_di",
        backend="deepinfra",
        model_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        max_tokens=16384,
    )
    with pytest.raises(ValueError, match="Unmatched Dev-Probe evaluation protocol"):
        validate_matched_eval_protocol(di_ctl, cands)

    # Catch asymmetric reasoning_budget_tokens prosthetic!
    prosthetic_cand = EvalProtocolSpec(
        arm_name="arm_c",
        backend="local-sushi",
        model_id="DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw",
        max_tokens=16384,
        memory_budget_gb=104,
        reasoning_budget_tokens=10240,
    )
    with pytest.raises(ValueError, match="reasoning_budget_tokens"):
        validate_matched_eval_protocol(ctl, [prosthetic_cand])


def test_stratified_trial_rows_covers_all_12_languages_and_repairs():
    langs = [
        ("metal", "metal3_msl"),
        ("metal", "metal4_msl"),
        ("metal", "zig_msl"),
        ("metal", "cpp_mlx"),
        ("cpu", "c11"),
        ("cpu", "cpp20"),
        ("cpu", "rust"),
        ("cpu", "zig"),
        ("cpu", "go"),
        ("cpu", "python"),
        ("cpu", "objcpp"),
        ("cpu", "arm64_asm"),
    ]
    pool = []
    for idx, (dom, lg) in enumerate(langs):
        # Skew sizes heavily (e.g. 50 metal3_msl vs 2 zig_msl) to verify minority strata aren't starved
        n_rep = 50 if lg == "metal3_msl" else 3
        for j in range(n_rep):
            pool.append({"id": f"{lg}_{j}", "domain": dom, "language": lg, "is_repair": (j % 2 == 0)})

    sample = stratified_trial_rows(pool, 24, seed=42)
    assert len(sample) == 24
    covered_langs = {r["language"] for r in sample}
    assert covered_langs == {lg for _, lg in langs}
    assert any(r["is_repair"] for r in sample) and any(not r["is_repair"] for r in sample)


def test_should_eliminate_arm_zero_false_eliminations():
    # Leader has 6/8 passes. Candidate has 1/4 passes so far -> max possible is 1 + 4 = 5 < 6 -> safe to eliminate!
    d1 = should_eliminate_arm(6, [True, False, False, False], total_tasks=8)
    assert d1.eliminate is True and d1.optimistic_max_passed == 5

    # Candidate has 2/4 passes so far -> max possible is 2 + 4 = 6 >= 6 -> MUST NOT eliminate!
    d2 = should_eliminate_arm(6, [True, True, False, False], total_tasks=8)
    assert d2.eliminate is False and d2.optimistic_max_passed == 6


def test_natural_clause_stop_positions_and_flip_table():
    # Build synthetic <think> text with 30 tokens of 4 chars each ("tok0", ..., with ".\n" at token 10 and 20)
    chunks = []
    ends = []
    cur = 0
    for i in range(30):
        piece = "end.\n" if i in (10, 21) else "word "
        chunks.append(piece)
        cur += len(piece)
        ends.append(cur)
    txt = "".join(chunks)
    snapped = natural_clause_stop_positions(txt, ends, target_tokens=(12, 20), window_tokens=4)
    assert snapped == [10, 21]

    flips = summarize_flip_table(
        {
            "t1": {"passed": False, "finish_reason": "length", "slice": "metal"},
            "t2": {"passed": True, "finish_reason": "stop", "slice": "cpu"},
            "t3": {"passed": False, "finish_reason": "length", "slice": "metal"},
        },
        {
            "arm_b": {
                "t1": {"passed": True, "finish_reason": "stop"},
                "t2": {"passed": True, "finish_reason": "stop"},
                "t3": {"passed": False, "finish_reason": "stop"},
            }
        },
    )
    assert flips["arm_b"]["net_pass_delta"] == 1
    assert flips["arm_b"]["wins_vs_stock"] == ["t1"]
    assert flips["arm_b"]["length_spins_cured"] == ["t1", "t3"]
    assert flips["arm_b"]["verified_spin_cures"] == ["t1"]
    assert flips["arm_b"]["degenerate_spin_exits"] == ["t3"]
    assert flips["arm_b"]["slices"]["metal"]["wins"] == 1

    # Missing task IDs must fail closed instead of crediting false spin cures!
    with pytest.raises(ValueError, match="missing"):
        summarize_flip_table(
            {"t1": {"passed": False, "finish_reason": "length"}, "t2": {"passed": True, "finish_reason": "stop"}},
            {"crashed_arm": {}},
        )


def test_loop_lab_allows_deepseek_t1_control_and_rejects_unflagged_t1(tmp_path: Path, monkeypatch):
    train = tmp_path / "data.jsonl"
    train.write_text('{"prompt":"q","completion":"a"}\n', encoding="utf-8")
    cfg = tmp_path / "study.json"
    cfg.write_text(
        json.dumps(
            {
                "bank": "bank",
                "binary": "sushi",
                "validation": "val",
                "models": {"deepseek": {"model": "1214", "adapter": "step-000240"}, "qwen": {}},
                "datasets": {"xray": str(train)},
            }
        ),
        encoding="utf-8",
    )
    study = loop_lab.Study(cfg)
    base_req = {"family": "deepseek", "mode": "both", "depth": 1, "lr": 1e-4, "gate": 5, "data": ["xray"], "steps": 4}
    # Unflagged depth=1 fit still rejected
    with pytest.raises(ValueError, match="Stock has no loop"):
        loop_lab.trial_args(study.spec, base_req)
    # Qwen control=True rejected
    with pytest.raises(ValueError, match="Control LoRA mode"):
        loop_lab.trial_args(study.spec, {**base_req, "family": "qwen", "control": True})

    # DeepSeek depth=1 control=True passes both fit and eval with --adapter!
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        if "loop-fit.py" in cmd[2]:
            out = Path(cmd[cmd.index("--out") + 1])
            (out / "adapter").mkdir(parents=True)
            (out / "events.jsonl").write_text(
                json.dumps({"event": "start", "args": {"depth": 1, "steps": 4, "family": "deepseek", "gate_mult": 5, "lr": 1e-4}, "elapsed_s": 0, "train_sha": "h"})
                + "\n"
                + json.dumps({"event": "complete", "elapsed_s": 10})
                + "\n"
            )

    monkeypatch.setattr(loop_lab.subprocess, "run", fake_run)
    study.submit({**base_req, "control": True})
    assert study.lock.acquire(timeout=3)
    study.lock.release()
    assert len(cmds) == 2
    assert "--adapter" in cmds[1] and cmds[1][cmds[1].index("--depth") + 1] == "1"


def test_deepseek_supervision_handles_multiturn_xray_repair_traces():
    tok = SimpleNamespace(think_start=100, think_end=101, eos=1)
    # Turn 1: prompt=[10, 100], assistant1=[21, 22, 101, 31, 32], tool_fb=[40, 41, 100], assistant2=[51, 52, 53, 101, 61, 62, 1]
    ids = [10, 100, 21, 22, 101, 31, 32, 40, 41, 100, 51, 52, 53, 101, 61, 62, 1]
    loss_mask = [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    ex = SimpleNamespace(
        example_id="xray_repair_1",
        input_ids=ids,
        prompt_len=2,
        seq_len=len(ids),
        loss_mask=loss_mask,
        think_spans=None,
    )
    r = supervision(ex, Path("/tmp/entry0"), tok, balance=False)
    assert r["mode"] == "think"
    assert r["loss_mask"] == loss_mask
    assert r["think_spans"] == [(2, 4), (10, 13)]
    assert r["think_tokens"] == (4 - 2) + (13 - 10)

    # Also test native TokenizedExample `labels` with -100 gaps on Turn-2 user/tool feedback
    labels = [ids[i] if loss_mask[i] else -100 for i in range(len(ids))]
    ex_labels = SimpleNamespace(
        example_id="xray_repair_labels",
        input_ids=ids,
        labels=labels,
        seq_len=len(ids),
    )
    r2 = supervision(ex_labels, Path("/tmp/entry1"), tok, balance=False)
    assert r2["loss_mask"] == loss_mask
    assert r2["think_spans"] == [(2, 4), (10, 13)]
