"""Mathematical invariance, CLI/config, checkpoint resume, and e2e verify tests for Eigen-SWA & Rank Teleportation.

All MLX and PyTorch tests force CPU execution (`mx.cpu` / `torch.device("cpu")`) so this suite
runs with zero Metal/CUDA GPU allocation.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from layerstream.cli import _build_run_config_from_args, build_parser
from layerstream.config import RunConfig
from layerstream.eigen_swa import (
    MLXLoRAGeometryController,
    TorchLoRAGeometryController,
    _update_channel_grad_sq_ema,
    align_lora_ema_procrustes_np,
    compute_lora_teleport_scales_np,
    curvature_filter_weights_np,
    is_gate_or_vector_param,
    resolve_eigen_swa_start_step,
    resolve_eigen_swa_tau,
    restore_row_rms_np,
    should_run_teleport,
)


def _write_tiny_qwen2_checkpoint(model_dir: Path, *, seed: int = 2026) -> None:
    from safetensors.numpy import save_file

    model_dir.mkdir(parents=True, exist_ok=True)
    h, inter, vocab, n_layers = 64, 128, 256, 4
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": n_layers,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": vocab,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": True,
            }
        )
    )
    rng = np.random.default_rng(seed)
    s = 0.04
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0, s, (vocab, h)).astype(np.float32),
        "model.norm.weight": np.ones((h,), dtype=np.float32),
    }
    for i in range(n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = rng.normal(0, s, (h, h)).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = rng.normal(0, s, (h // 2, h)).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = rng.normal(0, s, (h // 2, h)).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = rng.normal(0, s, (h, h)).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.bias"] = np.zeros((h,), dtype=np.float32)
        tensors[f"{p}.self_attn.k_proj.bias"] = np.zeros((h // 2,), dtype=np.float32)
        tensors[f"{p}.self_attn.v_proj.bias"] = np.zeros((h // 2,), dtype=np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = rng.normal(0, s, (inter, h)).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = rng.normal(0, s, (inter, h)).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = rng.normal(0, s, (h, inter)).astype(np.float32)
    save_file(tensors, str(model_dir / "model.safetensors"))


def test_fp64_lora_rank_teleport_forward_invariance_and_gradient_balance():
    """Verify exact Δ(A @ B) == 0 forward invariance and exact α=1 relative-gradient equalization."""
    rng = np.random.default_rng(1234)
    d_in, d_out, r = 64, 48, 8
    x = rng.normal(0.0, 1.0, size=(12, d_in))
    target = rng.normal(0.0, 1.0, size=(12, d_out))

    a = rng.normal(0.0, 0.5, size=(d_in, r)) * np.linspace(1.0, 4.0, r)[None, :]
    b = rng.normal(0.0, 0.01, size=(r, d_out)) * np.linspace(0.2, 1.5, r)[:, None]

    y_before = (x @ a) @ b
    err = 2.0 * (y_before - target)
    ga = x.T @ (err @ b.T)
    gb = (x @ a).T @ err

    na = np.linalg.norm(a, axis=0)
    nb = np.linalg.norm(b, axis=1)
    ga_norm = np.linalg.norm(ga, axis=0)
    gb_norm = np.linalg.norm(gb, axis=1)

    c, n_active = compute_lora_teleport_scales_np(
        na, nb, ga_norm, gb_norm, alpha=1.0, max_scale=100.0, min_factor_norm=1e-6
    )
    assert n_active == r
    a_tp = a * c[None, :]
    b_tp = b * (1.0 / c)[:, None]

    y_after = (x @ a_tp) @ b_tp
    np.testing.assert_allclose(y_after, y_before, rtol=1e-13, atol=1e-13)

    err_after = 2.0 * (y_after - target)
    ga_after = x.T @ (err_after @ b_tp.T)
    gb_after = (x @ a_tp).T @ err_after

    rel_a_after = np.linalg.norm(ga_after, axis=0) / np.linalg.norm(a_tp, axis=0)
    rel_b_after = np.linalg.norm(gb_after, axis=1) / np.linalg.norm(b_tp, axis=1)
    np.testing.assert_allclose(rel_a_after, rel_b_after, rtol=1e-12, atol=1e-12)


def test_eigen_swa_exact_rank_gauge_invariance_with_active_and_dormant_channels():
    """Adversarial Finding #1 regression: A_eval @ B_eval must be invariant under non-uniform C = diag(c_k)."""
    rng = np.random.default_rng(77)
    d_in, d_out, r = 32, 24, 6
    at = rng.normal(0.0, 0.4, (d_in, r)).astype(np.float64)
    bt = rng.normal(0.0, 0.2, (r, d_out)).astype(np.float64)

    # Rotate EMA by an orthogonal matrix + perturbation, plus 1 completely dormant zero channel (k=5).
    q_rot, _ = np.linalg.qr(rng.normal(size=(r - 1, r - 1)))
    q_full = np.eye(r)
    q_full[: r - 1, : r - 1] = q_rot
    ea = (at + rng.normal(0.0, 0.05, at.shape)) @ q_full
    eb = q_full.T @ (bt + rng.normal(0.0, 0.05, bt.shape))
    at[:, -1] = 0.2
    bt[-1, :] = 0.0
    ea[:, -1] = 0.2
    eb[-1, :] = 0.0

    va = np.exp(rng.normal(-6.0, 2.0, (d_in, r))).astype(np.float64)
    vb = np.exp(rng.normal(-6.0, 2.0, (r, d_out))).astype(np.float64)
    va[:, -1] = 0.0  # dormant channel
    vb[-1, :] = 0.0

    # Wildly non-uniform diagonal rank-gauge scale factors spanning 4 orders of magnitude!
    c = np.array([0.05, 0.3, 1.0, 4.2, 17.0, 1.0], dtype=np.float64)
    cinv = 1.0 / c

    for use_proc in (False, True):
        ea1, eb1 = (
            align_lora_ema_procrustes_np(ea, eb, at, bt, layout="mlx")
            if use_proc
            else (ea, eb)
        )
        la1 = curvature_filter_weights_np(va, lam_min=-0.2, lam_max=1.0, reduce_axis=0)
        lb1 = curvature_filter_weights_np(vb, lam_min=-0.2, lam_max=1.0, reduce_axis=1)
        w_eval_1 = (at + la1 * (ea1 - at)) @ (bt + lb1 * (eb1 - bt))

        # Apply covariant gauge transform (A_k, B_k, E_{A,k}, E_{B,k}, v_{A,k}, v_{B,k})
        at2 = at * c[None, :]
        bt2 = bt * cinv[:, None]
        ea2_in = ea * c[None, :]
        eb2_in = eb * cinv[:, None]
        va2 = va * (cinv * cinv)[None, :]
        vb2 = vb * (c * c)[:, None]

        ea2, eb2 = (
            align_lora_ema_procrustes_np(ea2_in, eb2_in, at2, bt2, layout="mlx")
            if use_proc
            else (ea2_in, eb2_in)
        )
        la2 = curvature_filter_weights_np(va2, lam_min=-0.2, lam_max=1.0, reduce_axis=0)
        lb2 = curvature_filter_weights_np(vb2, lam_min=-0.2, lam_max=1.0, reduce_axis=1)
        np.testing.assert_allclose(la2, la1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lb2, lb1, rtol=1e-12, atol=1e-12)
        w_eval_2 = (at2 + la2 * (ea2 - at2)) @ (bt2 + lb2 * (eb2 - bt2))
        np.testing.assert_allclose(w_eval_2, w_eval_1, rtol=1e-12, atol=1e-12)


def test_zero_init_dormant_channels_and_step1_grad_wakeup():
    """Dormant channels keep c_k == 1.0, and Step-1 G_{A,1}==0 does not attenuate Step-2 grad_sq_a by 10x."""
    na = np.array([0.8, 0.8, 0.8, 0.0], dtype=np.float64)
    nb = np.array([0.0, 1e-7, 0.05, 0.2], dtype=np.float64)
    ga = np.array([0.0, 1e-6, 0.02, 0.1], dtype=np.float64)
    gb = np.array([0.5, 0.5, 0.8, 0.1], dtype=np.float64)

    c, n_active = compute_lora_teleport_scales_np(
        na, nb, ga, gb, alpha=0.25, max_scale=1.5, min_factor_norm=1e-4
    )
    assert n_active == 1
    assert c[0] == 1.0 and c[1] == 1.0 and c[3] == 1.0
    assert c[2] < 1.0

    # Finding #9 regression: Step 1 records 0.0 on G_A, Step 2 wakes up with 4.0 -> must equal 4.0, not 0.4!
    store: dict[str, np.ndarray] = {}
    _update_channel_grad_sq_ema(store, "site0", np.array([0.0, 2.0]), beta=0.9)
    _update_channel_grad_sq_ema(store, "site0", np.array([4.0, 2.0]), beta=0.9)
    np.testing.assert_allclose(store["site0"], np.array([4.0, 2.0]), rtol=1e-12)
    # Non-finite transient gradient is ignored rather than poisoning store
    _update_channel_grad_sq_ema(store, "site0", np.array([np.nan, 10.0]), beta=0.9)
    np.testing.assert_allclose(store["site0"], np.array([4.0, 2.0]), rtol=1e-12)


def test_procrustes_degenerate_rank1_signflip_zero_b_and_linalg_error():
    """Test rank=1 opposite signs, B_T=0, collinear factors, PEFT layout, and LinAlgError fallback."""
    rng = np.random.default_rng(99)
    # 1. Rank=1 exact sign flip: (E_A, E_B) = (-A_T, -B_T) -> Q = [[-1]] recovers (+A_T, +B_T)!
    a1 = np.array([[1.0], [-2.0], [3.0]], dtype=np.float64)
    b1 = np.array([[0.5, -1.5]], dtype=np.float64)
    ea1, eb1 = align_lora_ema_procrustes_np(-a1, -b1, a1, b1, layout="mlx")
    np.testing.assert_allclose(ea1, a1, atol=1e-12)
    np.testing.assert_allclose(eb1, b1, atol=1e-12)

    # 2. B_T == 0 (zero-init) and rank-collapsed collinear columns
    at_z = rng.normal(size=(16, 4))
    bt_z = np.zeros((4, 12))
    ea_z, eb_z = align_lora_ema_procrustes_np(at_z, bt_z, at_z, bt_z, layout="mlx")
    np.testing.assert_allclose(ea_z @ eb_z, np.zeros((16, 12)), atol=1e-12)

    # 3. LinAlgError fallback returns original (ema_a, ema_b) without crashing readout
    with patch("numpy.linalg.svd", side_effect=np.linalg.LinAlgError("SVD did not converge")):
        ea_fb, eb_fb = align_lora_ema_procrustes_np(a1, b1, a1, b1, layout="mlx")
        np.testing.assert_array_equal(ea_fb, a1)
        np.testing.assert_array_equal(eb_fb, b1)


def test_curvature_filter_and_2d_3d_row_rms_restoration():
    """High-variance modes map toward lam_max; 2D Linear and 3D MoE SwitchLinear restore over feature_axis=-1."""
    v = np.array([[1e-10, 1e-6], [1e-2, 10.0]], dtype=np.float32)
    lam = curvature_filter_weights_np(v, lam_min=-0.2, lam_max=1.0)
    flat = lam.ravel()
    assert np.all(np.diff(flat) > 0)
    assert flat[0] < 0.1 and flat[-1] > 0.70

    v_canyon = np.full((4, 4), 1e-6, dtype=np.float32)
    v_canyon[3, 3] = 100.0
    assert float(curvature_filter_weights_np(v_canyon, lam_min=-0.2, lam_max=1.0)[3, 3]) > 0.95

    w2d = np.array([[3.0, 4.0], [0.6, 0.8]], dtype=np.float32)
    rms2d = np.array([[100.0], [25.0]], dtype=np.float32)
    np.testing.assert_allclose(np.linalg.norm(restore_row_rms_np(w2d, rms2d), axis=-1), [10.0, 5.0], rtol=1e-5)

    # 3D MoE SwitchLinear [num_experts=2, out_dims=2, in_dims=2]
    w3d = np.stack([w2d, w2d * 2.0], axis=0)
    rms3d = np.full((2, 2, 1), 49.0, dtype=np.float32)
    np.testing.assert_allclose(
        np.linalg.norm(restore_row_rms_np(w3d, rms3d), axis=-1), np.full((2, 2), 7.0), rtol=1e-5
    )


def test_gate_and_vector_parameter_classification():
    assert is_gate_or_vector_param("workspace_entry.gates.gs", (1, 1, 1))
    assert is_gate_or_vector_param("workspace_entry.gates.gs_pass", (4, 1, 1))
    assert is_gate_or_vector_param("workspace_entry.gs_pass", (4, 1, 1, 4096))
    assert is_gate_or_vector_param("workspace_entry.gm_rem", (4, 1, 1, 2048))
    assert is_gate_or_vector_param("norm.weight", (4096,))
    assert not is_gate_or_vector_param("blocks.0.self_attn.q_proj.lora_a", (4096, 16))
    assert not is_gate_or_vector_param("workspace_entry.mixer.down_proj.weight", (64, 8192))


def test_config_cli_yaml_overrides_and_validation_guards(tmp_path: Path):
    cfg = RunConfig(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        data="examples/sft_sample.jsonl",
        output_dir=str(tmp_path / "run"),
        eigen_swa=True,
        rank_teleport=True,
        steps=80,
    )
    cfg.validate()
    assert resolve_eigen_swa_tau(80, cfg.eigen_swa_tau) == pytest.approx(6.4)
    assert resolve_eigen_swa_start_step(80, cfg.eigen_swa_start_frac) == 56
    assert not should_run_teleport(4, 80, cfg, lora_lr=1e-4)
    assert should_run_teleport(30, 80, cfg, lora_lr=1e-4)
    assert not should_run_teleport(80, 80, cfg, lora_lr=1e-4)

    yaml_path = tmp_path / "cfg.yaml"
    cfg.save(yaml_path)

    # Verify CLI --no-eigen-swa and --no-rank-teleport cleanly override YAML `true`!
    parser = build_parser()
    ns_off = parser.parse_args(
        ["train", "--config", str(yaml_path), "--no-eigen-swa", "--no-rank-teleport"]
    )
    cfg_off = _build_run_config_from_args(ns_off)
    assert cfg_off.eigen_swa is False
    assert cfg_off.rank_teleport is False

    # Verify invalid tau <= 1.0, train_full_suffix + eigen_swa, and train_full_suffix + rank_teleport fail upfront!
    with pytest.raises(ValueError, match="eigen_swa_tau"):
        RunConfig(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            data="examples/sft_sample.jsonl",
            output_dir=str(tmp_path / "bad_tau"),
            eigen_swa=True,
            eigen_swa_tau=1.0,
        ).validate()

    with pytest.raises(ValueError, match="eigen_swa supports LoRA"):
        RunConfig(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            data="examples/sft_sample.jsonl",
            output_dir=str(tmp_path / "bad_full_eswa"),
            train_full_suffix=True,
            eigen_swa=True,
        ).validate()

    with pytest.raises(ValueError, match="rank_teleport requires positive-rank LoRA"):
        ns_bad = parser.parse_args(
            [
                "train",
                "--model",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "--data",
                "examples/sft_sample.jsonl",
                "--output",
                str(tmp_path / "bad_cli"),
                "--train-full-suffix",
                "--rank-teleport",
            ]
        )
        _build_run_config_from_args(ns_bad)


def test_horizon_extension_resume_clears_stale_pre_extension_ema(tmp_path: Path):
    """Adversarial Finding #2 regression: extending steps 100 -> 200 clears stale step-100 EMA across [101, 139]."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        class _Mod(nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_a = mx.ones((8, 2), dtype=mx.float32)
                self.lora_b = mx.ones((2, 8), dtype=mx.float32)

        mod = _Mod()
        cfg100 = RunConfig(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            data="examples/sft_sample.jsonl",
            output_dir=str(tmp_path / "r100"),
            steps=100,
            eigen_swa=True,
            eigen_swa_start_frac=0.70,
        )
        c1 = MLXLoRAGeometryController(cfg100)
        for s in range(70, 101):
            c1.update_ema_mlx(mod, step=s)
        assert c1.eigen_swa_ready and c1.last_ema_step == 100
        ckpt = tmp_path / "geometry_state.npz"
        c1.save(ckpt)

        # Resume with extended horizon --steps 200 (`new_start_step = 140 > 100 + 1`)
        cfg200 = dataclasses.replace(cfg100, steps=200)
        c2 = MLXLoRAGeometryController(cfg200)
        c2.load(ckpt)
        assert not c2.eigen_swa_ready
        assert c2.ema_updates == 0
        assert c2.ema == {}

        # Early stop at step 125 must still report eigen_swa_ready == False
        mod.lora_a = mx.ones((8, 2), dtype=mx.float32) * 5.0
        c2.update_ema_mlx(mod, step=125)
        assert not c2.eigen_swa_ready

        # Entering new window [140..200] re-seeds cleanly at 5.0 (zero stale 1.0 bleed!)
        c2.update_ema_mlx(mod, step=140)
        c2.update_ema_mlx(mod, step=141)
        assert c2.eigen_swa_ready
        np.testing.assert_allclose(c2.ema["lora_a"], 5.0, atol=1e-6)
    finally:
        mx.set_default_device(prev_dev)


def test_e2e_trainer_mlx_cpu_accept_reject_dpo_looped_and_warm_session(tmp_path: Path):
    """End-to-end CPU tests covering SFT accept, SFT val-gate reject+rollback, looped_sft, DPO, and warm.Session."""
    mx = pytest.importorskip("mlx.core")
    from layerstream.trainer import LayerStreamTrainer
    from layerstream.verify import verify_adapter
    from layerstream.warm import Session

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model_dir = tmp_path / "tiny_qwen2"
        _write_tiny_qwen2_checkpoint(model_dir)

        data_path = tmp_path / "train.jsonl"
        val_path = tmp_path / "val.jsonl"
        rows = [
            json.dumps({"prompt": f"Solve item {k}:", "completion": f"The exact answer is {k * 7}."})
            for k in range(12)
        ]
        data_path.write_text("\n".join(rows[:9]) + "\n")
        val_path.write_text("\n".join(rows[9:]) + "\n")

        # 1. Standard SFT + Eigen-SWA + Rank Teleportation + frozen readout layer + `verify_adapter`
        out_sft = tmp_path / "run_sft"
        cfg_sft = RunConfig(
            model=str(model_dir),
            data=str(data_path),
            val_data=str(val_path),
            output_dir=str(out_sft),
            backend="mlx",
            boundary_layer=1,
            freeze_readout_layers=1,
            quant_mode="bf16",
            lora_rank=4,
            lora_alpha=8.0,
            steps=10,
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=3e-3,
            save_every_steps=5,
            eigen_swa=True,
            eigen_swa_start_frac=0.5,
            rank_teleport=True,
            teleport_every_steps=3,
            teleport_start_frac=0.2,
        )
        cfg_sft.eval.eval_every_steps = 5
        st_sft = LayerStreamTrainer(cfg_sft).run()
        assert st_sft["state"] == "completed"
        rep_sft = json.loads((out_sft / "eval_report.json").read_text())
        assert rep_sft["eigen_swa"]["applied"] is True
        assert verify_adapter(out_sft)["loaded_tensors"] > 0

        # 2. Forced `eigen_swa_val_gate=True` REJECTION (`accepted=False`): corrupt EMA right before readout,
        # verify rollback to raw weights, export of `eigen_swa_candidate_adapters/`, and `verify_adapter` pass!
        out_rej = tmp_path / "run_reject"
        cfg_rej = dataclasses.replace(cfg_sft, output_dir=str(out_rej), rank_teleport=False)
        orig_apply = MLXLoRAGeometryController.build_filtered_mlx_params

        def _poison_eswa(self_ctrl, mx_mod, container, bindings):
            flat, stats = orig_apply(self_ctrl, mx_mod, container, bindings)
            bad = {k: mx_mod.array(np.full(v.shape, 25.0, dtype=np.float32)) for k, v in flat.items()}
            return bad, stats

        with patch.object(MLXLoRAGeometryController, "build_filtered_mlx_params", _poison_eswa):
            st_rej = LayerStreamTrainer(cfg_rej).run()
        assert st_rej["state"] == "completed"
        rep_rej = json.loads((out_rej / "eval_report.json").read_text())
        assert rep_rej["eigen_swa"]["accepted"] is False
        assert rep_rej["eigen_swa"]["delta_nll"] > 0.0
        assert (out_rej / "eigen_swa_candidate_adapters" / "mlx_adapter" / "adapters.safetensors").is_file()
        assert verify_adapter(out_rej)["loaded_tensors"] > 0

        # 3. `looped_sft` with `MLXWorkspaceEntry` (`gate_optimizer` + `mixer_optimizer`)
        out_loop = tmp_path / "run_loop"
        cfg_loop = RunConfig(
            model=str(model_dir),
            data=str(data_path),
            val_data=str(val_path),
            output_dir=str(out_loop),
            backend="mlx",
            objective="looped_sft",
            boundary_layer=1,
            loop_core_span="1-2",
            freeze_readout_layers=1,
            quant_mode="bf16",
            lora_rank=4,
            steps=6,
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=2e-3,
            eigen_swa=True,
            eigen_swa_start_frac=0.3,
            rank_teleport=True,
            teleport_every_steps=2,
            teleport_start_frac=0.2,
        )
        st_loop = LayerStreamTrainer(cfg_loop).run()
        assert st_loop["state"] == "completed"
        rep_loop = json.loads((out_loop / "eval_report.json").read_text())
        assert rep_loop["eigen_swa"]["applied"] is True

        # 4. `dpo` preference-loss validation gating (`gate_metric == "dpo_loss"`)
        dpo_train = tmp_path / "dpo_train.jsonl"
        dpo_val = tmp_path / "dpo_val.jsonl"
        dpo_rows = [
            json.dumps({"prompt": f"Q{k}:", "chosen": f"Good {k}", "rejected": f"Bad {k}"})
            for k in range(8)
        ]
        dpo_train.write_text("\n".join(dpo_rows[:6]) + "\n")
        dpo_val.write_text("\n".join(dpo_rows[6:]) + "\n")
        out_dpo = tmp_path / "run_dpo"
        cfg_dpo = RunConfig(
            model=str(model_dir),
            data=str(dpo_train),
            val_data=str(dpo_val),
            output_dir=str(out_dpo),
            backend="mlx",
            objective="dpo",
            boundary_layer=2,
            quant_mode="bf16",
            lora_rank=4,
            steps=6,
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=2e-3,
            eigen_swa=True,
            eigen_swa_start_frac=0.3,
        )
        st_dpo = LayerStreamTrainer(cfg_dpo).run()
        assert st_dpo["state"] == "completed"
        rep_dpo = json.loads((out_dpo / "eval_report.json").read_text())
        assert rep_dpo["eigen_swa"]["gate_metric"] == "dpo_loss"
        assert "raw_dpo_loss" in rep_dpo["eigen_swa"]

        # 5. `warm.Session.setup` multi-trial geometry reset (`eigen_swa=True -> False -> True`)
        from layerstream.backends import create_backend

        warm_backend = create_backend("mlx", str(model_dir))
        sess = Session()
        sess.setup(warm_backend, 2, cfg_sft)
        assert warm_backend._geometry.eigen_swa_enabled is True
        warm_backend._geometry.ema_updates = 9
        cfg_disabled = dataclasses.replace(cfg_sft, eigen_swa=False, rank_teleport=False)
        sess.setup(warm_backend, 2, cfg_disabled)
        assert warm_backend._geometry.eigen_swa_enabled is False
        assert warm_backend._geometry.ema_updates == 0
    finally:
        mx.set_default_device(prev_dev)


def test_torch_geometry_controller_cpu(tmp_path: Path):
    """Test TorchLoRAGeometryController on CPU when PyTorch is installed."""
    torch = pytest.importorskip("torch")

    class _MockTorchLoRA(torch.nn.Module):
        def __init__(self):
            super().__init__()
            gen = torch.Generator().manual_seed(11)
            self.lora_A = torch.nn.Parameter(torch.randn((4, 16), generator=gen) * 0.5)
            self.lora_B = torch.nn.Parameter(torch.randn((12, 4), generator=gen) * 0.02)
            self.cache_invalidated = 0

        def invalidate_eval_cache(self):
            self.cache_invalidated += 1

    mod = _MockTorchLoRA()
    lora_modules = {"model.layers.0.self_attn.q_proj": mod}
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-3, amsgrad=True)

    x = torch.randn(5, 16)
    loss = ((x @ mod.lora_A.T) @ mod.lora_B.T).square().sum()
    loss.backward()

    cfg = RunConfig(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        data="examples/sft_sample.jsonl",
        output_dir=str(tmp_path / "torch_ctrl"),
        steps=20,
        eigen_swa=True,
        eigen_swa_start_frac=0.2,
        rank_teleport=True,
        teleport_every_steps=5,
        teleport_start_frac=0.2,
    )
    ctrl = TorchLoRAGeometryController(cfg)
    ctrl.record_lora_grads(lora_modules)
    opt.step()

    named = {
        "model.layers.0.self_attn.q_proj.lora_A": mod.lora_A,
        "model.layers.0.self_attn.q_proj.lora_B": mod.lora_B,
    }
    ctrl.update_ema_torch(named, step=4)
    ctrl.update_ema_torch(named, step=5)

    w_before = (mod.lora_B.detach() @ mod.lora_A.detach()).numpy()
    tp = ctrl.maybe_teleport_torch(
        torch, lora_modules, opt, step=5, total_steps=20, config=cfg, lora_lr=1e-3
    )
    assert tp is not None and tp["teleported_sites"] == 1
    assert mod.cache_invalidated >= 1
    w_after = (mod.lora_B.detach() @ mod.lora_A.detach()).numpy()
    np.testing.assert_allclose(w_after, w_before, rtol=1e-5, atol=1e-6)

    stats = ctrl.apply_eigen_swa_torch(torch, named, lora_modules, opt)
    assert stats["filtered_tensors"] == 2
    assert stats["procrustes_aligned_pairs"] == 1
