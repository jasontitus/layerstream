"""Tests for DeepSeek-V4.1 / Qwen3.8-Next / Qwen4-35B hardware fit plans and cross-repo optimizations."""

from __future__ import annotations

import json

import pytest

from layerstream.config import RunConfig
from layerstream.data import TokenizedExample
from layerstream.evaluator import build_engine_launch_commands
from layerstream.hardware import HardwareProfile, plan_training_fit
from layerstream.optimizations import (
    StepRNGStreams,
    TokenBudgetScheduler,
    audit_training_configuration,
    extract_code_from_completion,
    fuse_lora_pair_at_bind,
    grade_python_stdin_cases,
    lora_addmm,
    mcnemar_paired_stats,
    torch_chunked_seq_nll_and_topk,
    torch_detached_chunked_head_backward,
    values_strict_equal,
)


def _mock_mac_hw(ram_gb: float) -> HardwareProfile:
    return HardwareProfile(
        os_name="darwin",
        arch="arm64",
        accelerator="metal",
        device_name="Apple M5 Max",
        unified_memory=True,
        accelerator_total_gb=ram_gb,
        accelerator_free_gb=ram_gb * 0.85,
        host_ram_total_gb=ram_gb,
        host_ram_usable_gb=ram_gb * 0.85,
        cgroup_limit_gb=None,
        disk_free_gb=500.0,
    )


def test_deepseek_v41_and_qwen_fit_on_64gb_and_128gb() -> None:
    # 1. DeepSeek-V4.1-Flash-1017 (552B MoE) on a 64 GB Mac!
    plan_64 = plan_training_fit(
        "deepseek-v4.1-1017",
        hardware=_mock_mac_hw(64.0),
        quant_mode="auto",
        cache_dtype="fp8",
        purge_prefix_shards=True,
    )
    assert plan_64.fits_in_memory is True
    assert plan_64.training_peak_gb <= plan_64.usable_compute_gb + 0.25
    assert plan_64.precache_peak_gb <= 15.0
    assert plan_64.boundary_layer >= 20  # Respects shared compressed-KV boundary 20
    assert plan_64.purged_prefix_shards_gb > 50.0

    # 2. DeepSeek-V4.1 STQ-1.75bpw Looped-Depth on a 128 GB Mac!
    plan_128 = plan_training_fit(
        "deepseek-v4.1-stq-1.75bpw",
        hardware=_mock_mac_hw(128.0),
        objective="looped_sft",
        cache_dtype="fp8",
    )
    assert plan_128.fits_in_memory is True
    assert plan_128.boundary_layer == 20
    assert plan_128.freeze_readout_layers == 2

    # 3. Qwen4-35B-A3B & Qwen3.8-Flash-Next (180B) fit cleanly on 64 GB
    q4_plan = plan_training_fit("qwen4-35b-a3b", hardware=_mock_mac_hw(64.0), objective="looped_sft")
    assert q4_plan.fits_in_memory is True
    qn_plan = plan_training_fit("qwen3.8-flash-next", hardware=_mock_mac_hw(64.0), quant_mode="gsq_rco")
    assert qn_plan.fits_in_memory is True

    # 4. Explicit freeze_readout_layers propagates cleanly on sft and dpo plans
    m5_sft_unfrozen = plan_training_fit(
        "NemoChonk-Nano-95B-A7B-Preview-Sushi",
        hardware=_mock_mac_hw(128.0),
        objective="sft",
        boundary_layer=48,
        lora_rank=32,
        freeze_readout_layers=0,
    )
    m5_dpo_frozen = plan_training_fit(
        "NemoChonk-Nano-95B-A7B-Preview-Sushi",
        hardware=_mock_mac_hw(128.0),
        objective="dpo",
        boundary_layer=48,
        lora_rank=32,
        freeze_readout_layers=2,
    )
    assert m5_sft_unfrozen.freeze_readout_layers == 0
    assert m5_dpo_frozen.freeze_readout_layers == 2
    assert m5_dpo_frozen.head_and_lora_gb <= m5_sft_unfrozen.head_and_lora_gb


def test_seed_zero_decoupled_rng_and_scheduler() -> None:
    # Verify seed=0 batch draws and dropout draws are NOT equal (fixing REVIEW §7.1 bug!)
    streams = StepRNGStreams(0)
    matches = sum(
        1 for step in range(1, 200) if streams.batch_rng(step).random() == streams.dropout_rng(step).random()
    )
    assert matches == 0

    sup = [
        [
            TokenizedExample(
                example_id=f"s{i}",
                cache_key=f"k{i}",
                group_id=f"g{i}",
                input_ids=[1] * (600 if i < 4 else 1600),
                labels=[-100, 2] * (300 if i < 4 else 800),
                prompt_text="p",
                response_text="r",
            )
        ]
        for i in range(6)
    ]
    ret = [[sup[0][0]]]
    sched = TokenBudgetScheduler(
        sup,
        ret,
        seed=0,
        ret_frac=0.3,
        pass_tokens=1000,
        long_row_tokens=1200,
        long_row_max_passes=2,
    )
    seen_sup: set[str] = set()
    for step in range(1, 25):
        mbs, depth = sched.next_step_microbatches(step, 2, max_train_passes=3, t2_prob=0.0)
        for mb in mbs:
            if any(ex.seq_len > 1200 for ex in mb):
                assert depth <= 2
            for ex in mb:
                seen_sup.add(ex.example_id)
    # Every single supervised row was visited without retention cursor starvation!
    assert len(seen_sup) == 6


def test_detached_chunked_head_exact_grad_and_fused_bf16_lora() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(0)
    B, S, D, V = 1, 40, 32, 96
    norm = nn.LayerNorm(D)
    head = nn.Linear(D, V, bias=False)
    for p in list(norm.parameters()) + list(head.parameters()):
        p.requires_grad_(False)

    # First 20 tokens pure prompt (-100), last 20 supervised
    labels = torch.tensor([[-100] * 21 + list(range(5, 25))], dtype=torch.long)

    h_ref = torch.randn((B, S + 1, D), requires_grad=True)
    logits_ref = head(norm(h_ref[:, :-1])).float()
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
    loss_ref.backward()

    h_opt = h_ref.detach().clone().requires_grad_(True)
    L_d1, tk_v, tk_i, _ = torch_chunked_seq_nll_and_topk(
        (h_opt[:, :-1].detach() + 0.1), labels[:, 1:], head, norm, chunk_size=16, topk=16
    )
    stats = torch_detached_chunked_head_backward(
        h_opt,
        labels,
        head,
        norm,
        chunk_size=16,
        L_d1=L_d1,
        tk_vals_d1=tk_v,
        tk_idx_d1=tk_i,
        kl_weight=0.0,
        prog_margin_w=0.0,
    )
    assert abs(stats["ce_loss"] - float(loss_ref.item())) < 1e-5
    assert torch.allclose(h_opt.grad, h_ref.grad, atol=1e-5)

    # Fused BF16 lora_addmm & dual-projection concatenation parity
    x = torch.randn((2, 8, 32), dtype=torch.float32)
    base1 = torch.randn((2, 8, 16), dtype=torch.float32)
    base2 = torch.randn((2, 8, 24), dtype=torch.float32)
    a1, b1 = torch.randn((4, 32)), torch.randn((16, 4))
    a2, b2 = torch.randn((4, 32)), torch.randn((24, 4))
    scale = 2.0
    a_cat, b_blk = fuse_lora_pair_at_bind(a1, b1, a2, b2, scale, "cpu", torch.float32)
    fused_out = lora_addmm(torch.cat([base1, base2], dim=-1), x, a_cat, b_blk)
    ref1 = base1 + F.linear(F.linear(x, a1), b1) * scale
    ref2 = base2 + F.linear(F.linear(x, a2), b2) * scale
    assert torch.allclose(fused_out, torch.cat([ref1, ref2], dim=-1), atol=1e-5)


def test_preflight_auditor_launch_json_and_hardened_grader() -> None:
    audit = audit_training_configuration(
        num_layers=40,
        boundary_layer=20,
        objective="looped_sft",
        lora_rank=16,
        freeze_readout_layers=0,
        loop_core_span="24-35",
        steps=60,
        learning_rate=1e-5,
        gate_lr_mult=1.0,
        warmup_ratio=0.2,
        freeze_lora_steps=20,
        stem_ram_cache_gb=180.0,
        unified_memory=True,
        total_ram_gb=512.0,
    )
    # Must clamp >96 GB StemHostCache on macOS UMA and warn on tiny gate LR & readout guard
    assert audit.safe_stem_ram_cache_gb <= 96.0
    assert len(audit.warnings) >= 2

    cfg = RunConfig(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", data="d.jsonl", output_dir="runs/x", objective="looped_sft")
    cmds = build_engine_launch_commands(cfg, {"peft_dir": "/p", "mlx_adapter_dir": "/m", "sushi_adapter_dir": "/s"}, tp_size=4)
    assert "unset PYTORCH_CUDA_ALLOC_CONF" in cmds["vllm"]
    assert "FULL_DECODE_ONLY" in cmds["vllm"]
    # Extract the single-quoted JSON passed to --compilation-config and verify valid JSON!
    json_str = cmds["vllm"].split("--compilation-config '")[1].split("'")[0]
    parsed_cc = json.loads(json_str)
    assert parsed_cc == {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}

    # Code fence extraction (`python3`, `PY`, skipping `<think>`) + strict bool/int + offline grading
    reply = "<think>Let's solve</think>\n```PYTHON3\nimport sys\nn = int(sys.stdin.read().strip())\nprint(n * 2)\n```"
    assert "n * 2" in extract_code_from_completion(reply)
    assert values_strict_equal(True, 1) is False
    assert values_strict_equal(1, 1) is True

    g_ok = grade_python_stdin_cases(reply, [("21\n", "42\n")], finish_reason="stop")
    assert g_ok["passed"] is True
    g_cap = grade_python_stdin_cases(reply, [("21\n", "42\n")], finish_reason="length")
    assert g_cap["passed"] is False and "non_stop_finish" in g_cap["reason"]

    stats = mcnemar_paired_stats([False, False, False, False, True], [True, True, True, True, True])
    assert stats["wins"] == 4 and stats["losses"] == 0
    assert stats["mcnemar_exact_p"] == 0.125


def test_24gb_m5_macbook_fit_and_incremental_symlink_shard_purge(tmp_path) -> None:
    from safetensors.numpy import save_file

    from layerstream.shards import SafetensorsShardStreamer

    hw_24 = _mock_mac_hw(24.0)
    for model_key, obj in [
        ("inkling-2-mini", "sft"),
        ("qwen4-35b-a3b", "looped_sft"),
        ("llama-3.3-70b", "sft"),
        ("deepseek-v4.1-stq-1.75bpw", "sft"),
    ]:
        plan = plan_training_fit(
            model_key,
            hardware=hw_24,
            max_seq_len=128,
            objective=obj,
            quant_mode="auto",
            cache_dtype="fp8",
            purge_prefix_shards=True,
        )
        assert plan.fits_in_memory is True
        assert plan.training_peak_gb <= plan.usable_compute_gb + 0.25
        assert plan.precache_peak_gb <= (9.0 if model_key.startswith("deepseek") else 6.0)

    # Simulate HuggingFace Hub cache layout: snapshots/<rev>/shard.safetensors -> ../../blobs/<hash>
    import numpy as np

    blobs_dir = tmp_path / "models--org--m" / "blobs"
    snap_dir = tmp_path / "models--org--m" / "snapshots" / "rev1"
    blobs_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    b0 = blobs_dir / "blob_s0"
    b1 = blobs_dir / "blob_s1"
    b2 = blobs_dir / "blob_s2"
    save_file({"model.embed_tokens.weight": np.zeros((8, 4), dtype=np.float32)}, str(b0))
    save_file({"model.layers.0.mlp.down_proj.weight": np.zeros((4, 4), dtype=np.float32)}, str(b1))
    save_file({"model.layers.1.mlp.down_proj.weight": np.zeros((4, 4), dtype=np.float32), "model.norm.weight": np.ones((4,), dtype=np.float32)}, str(b2))

    (snap_dir / "shard-0.safetensors").symlink_to(b0)
    (snap_dir / "shard-1.safetensors").symlink_to(b1)
    (snap_dir / "shard-2.safetensors").symlink_to(b2)
    # Omit tie_word_embeddings AND omit lm_head.weight -> must protect shard-0 automatically!
    (snap_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "hidden_size": 4}))
    (snap_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "shard-0.safetensors",
                    "model.layers.0.mlp.down_proj.weight": "shard-1.safetensors",
                    "model.layers.1.mlp.down_proj.weight": "shard-2.safetensors",
                    "model.norm.weight": "shard-2.safetensors",
                }
            }
        )
    )

    streamer = SafetensorsShardStreamer(snap_dir, evict_page_cache=False)
    # Stage embed_tokens (up_to_layer=-1): shard-0 has no explicit lm_head, so tied fallback protects it!
    p_emb = streamer.purge_prefix_shards(boundary_layer=1, up_to_layer=-1)
    assert p_emb["purged_shards"] == []
    assert b0.is_file()

    # Stage layer 0 (up_to_layer=0): shard-1 is exclusively frozen layer 0 -> symlink AND backing blob deleted!
    p_l0 = streamer.purge_prefix_shards(boundary_layer=1, up_to_layer=0)
    assert p_l0["purged_shards"] == ["shard-1.safetensors"]
    assert not (snap_dir / "shard-1.safetensors").exists()
    assert not b1.exists()
    assert b0.is_file() and b2.is_file()


def test_detached_head_3d_4d_hc_rank_preservation_mean_sqrt_batch_parity() -> None:
    """Gate-4 & rank-safety guard: 3D/4D HC norm rank preserved, exact ce_loss & grad under mean/sqrt & B>=1."""
    import torch

    torch.manual_seed(2026)

    class _Strict4DHCNorm(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.ln = torch.nn.LayerNorm(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim != 4:
                raise AssertionError(f"Expected 4D [B, S, HC, D], got {x.shape}")
            return self.ln(x.mean(dim=2))

    head = torch.nn.Linear(32, 128, bias=False)
    norm4d = _Strict4DHCNorm(32)

    for bsz in (1, 2):
        # Prime S=73 (+1 causal shift = 74), spanning pure-prompt chunk, mixed chunk, and pure-completion chunk
        h0 = torch.randn((bsz, 74, 4, 32), dtype=torch.float32)
        lbl_rows = []
        for bi in range(bsz):
            prompt_n = 21 + bi * 9
            lbl_rows.append([-100] * prompt_n + [int((i * 7 + bi) % 128) for i in range(74 - prompt_n)])
        labels = torch.tensor(lbl_rows, dtype=torch.long)

        for ce_mode in ("mean", "sqrt"):
            h_opt = h0.clone().requires_grad_(True)
            stats = torch_detached_chunked_head_backward(
                h_opt,
                labels,
                head,
                norm4d,
                chunk_size=16,
                per_doc_ce_mode=ce_mode,
                kl_weight=0.0,
                prog_margin_w=0.0,
            )

            # Full reference forward/backward
            h_ref = h0.clone().requires_grad_(True)
            logits_ref = head(norm4d(h_ref[:, :-1])).float()
            tgt = labels[:, 1:]
            vm = (tgt != -100).float()
            sup_c = vm.sum(dim=-1)
            lse = torch.logsumexp(logits_ref, dim=-1)
            t_log = logits_ref.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            nll = (lse - t_log) * vm
            per_seq_mean = (nll.sum(dim=-1) / sup_c.clamp_min(1.0)).mean()
            denom = torch.sqrt(sup_c.clamp_min(1.0)) if ce_mode == "sqrt" else sup_c.clamp_min(1.0)
            n_ce = (sup_c > 0).sum().clamp_min(1).float()
            loss_ref = (nll.sum(dim=-1) / (n_ce * denom)).sum()
            loss_ref.backward()

            assert abs(stats["ce_loss"] - float(per_seq_mean.item())) < 1e-6
            assert torch.allclose(h_opt.grad, h_ref.grad, atol=1e-5, rtol=1e-5)


def test_cgroup_local_usage_cuda_guard_mistral5_auto_mlx_and_full_suffix_plan(monkeypatch) -> None:
    import torch

    import layerstream.hardware as hw_mod
    from layerstream.preflight import preflight as preflight_inspect

    # 1. Host with nvidia-smi on PATH + CPU-only torch (`cuda.is_available() == False`) must NOT report accelerator=cuda
    monkeypatch.setattr(
        hw_mod,
        "_probe_nvidia_smi",
        lambda: {"name": "Fake H100", "count": 1, "total_gb": 80.0, "free_gb": 80.0, "util": 0.0, "watts": 70.0},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    detected = hw_mod.detect_hardware(".")
    assert detected.accelerator != "cuda"

    # 2. Container-local cgroup usage: 64 GiB container using only 2 GiB on a busy 512 GiB host (400 GiB host used)
    class _FakeVM:
        total = int(512 * (1024**3))
        available = int(112 * (1024**3))

    monkeypatch.setattr(hw_mod.psutil, "virtual_memory", lambda: _FakeVM())
    monkeypatch.setattr(hw_mod, "read_cgroup_memory_limit_bytes", lambda: int(64 * (1024**3)))
    monkeypatch.setattr(hw_mod, "read_cgroup_memory_used_bytes", lambda: int(2 * (1024**3)))
    cg_hw = hw_mod.detect_hardware(".")
    assert cg_hw.host_ram_total_gb == 64.0
    assert cg_hw.host_ram_usable_gb == 62.0  # Not falsely clamped to 32.0 GiB by host-wide usage!

    # 3. Mistral 5 under backend="auto" on Linux routes to recommended_backend="mlx" (not falsely blocked as torch)
    linux_cpu_hw = HardwareProfile(
        os_name="linux",
        arch="x86_64",
        accelerator="cpu",
        device_name="Xeon",
        unified_memory=True,
        accelerator_total_gb=128.0,
        accelerator_free_gb=110.0,
        host_ram_total_gb=128.0,
        host_ram_usable_gb=110.0,
        cgroup_limit_gb=None,
        disk_free_gb=500.0,
    )
    m5_plan = plan_training_fit("nemochonk-nano", hardware=linux_cpu_hw, backend="auto")
    assert m5_plan.recommended_backend == "mlx"
    m5_rep = preflight_inspect("nemochonk-nano", hardware=linux_cpu_hw, backend="auto")
    assert not any("Select the MLX backend" in issue for issue in m5_rep["compatibility"]["issues"])

    # 4. train_full_suffix=True accounts for full suffix AdamW optimizer memory; looped_sft rank=0 accounts for WorkspaceEntry
    lora_plan = plan_training_fit("llama-3.3-70b", hardware=linux_cpu_hw, boundary_layer=76, quant_mode="bf16", train_full_suffix=False)
    full_plan = plan_training_fit("llama-3.3-70b", hardware=linux_cpu_hw, boundary_layer=76, quant_mode="bf16", train_full_suffix=True)
    assert full_plan.head_and_lora_gb > lora_plan.head_and_lora_gb + 10.0

    z_sft = plan_training_fit("llama-3.3-70b", hardware=linux_cpu_hw, boundary_layer=76, objective="sft", lora_rank=0)
    z_loop = plan_training_fit("llama-3.3-70b", hardware=linux_cpu_hw, boundary_layer=76, objective="looped_sft", lora_rank=0)
    assert z_loop.head_and_lora_gb > z_sft.head_and_lora_gb

