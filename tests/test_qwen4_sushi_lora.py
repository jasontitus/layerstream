"""End-to-end tests for Qwen4 regular (`T=1`) LoRA (`--lora <dir>`) export, verification, promotion, and deployment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from layerstream import deployment, evaluator, lab, verify
from layerstream.config import (
    QWEN4_SUSHI_LORA_TARGETS,
    RunConfig,
    build_sushi_lora_metadata,
)
from layerstream.supervisor import JobSupervisor


def _write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def _build_qwen4_run_fixture(
    studio: JobSupervisor,
    *,
    name: str = "qwen4_sft_run",
    model_type: str = "qwen4_moe",
    targets: list[str] | None = None,
    rank: int = 4,
    alpha: float = 8.0,
    quant_mode: str = "stq_4",
) -> tuple[Path, Path]:
    model_dir = studio.workspace_dir / f"model_{name}"
    model_dir.mkdir(parents=True, exist_ok=True)
    if model_type == "mistral5":
        _write_json(model_dir / "params.json", {"dim": 64, "n_layers": 4})
    else:
        _write_json(
            model_dir / "config.json",
            {
                "model_type": model_type,
                "text_config": {
                    "model_type": f"{model_type}_text" if not model_type.endswith("_text") else model_type,
                    "num_hidden_layers": 4,
                    "hidden_size": 64,
                },
            },
        )

    use_targets = targets or [
        "linear_attn.in_proj_qkv",
        "linear_attn.out_proj",
        "mlp.gate",
        "mlp.shared_expert_gate",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    ]
    layers = [2, 3]
    scale = alpha / float(rank)

    run = studio.runs_root / name
    exp = run / "exported_adapters"
    mlx_dir = exp / "mlx_adapter"
    peft_dir = exp / "peft"
    sushi_dir = exp / "sushi_adapter"
    for d in (mlx_dir, peft_dir, sushi_dir):
        d.mkdir(parents=True, exist_ok=True)

    mlx_t: dict[str, np.ndarray] = {}
    peft_t: dict[str, np.ndarray] = {}
    sushi_t: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(42)

    for lidx in layers:
        for tpath in use_targets:
            if tpath == "self_attn.q_proj" and lidx != 3:
                continue
            if tpath.startswith("linear_attn.") and lidx == 3:
                continue
            a = rng.standard_normal((16, rank)).astype(np.float32) * 0.05
            b = rng.standard_normal((rank, 8)).astype(np.float32) * 0.05
            key = f"model.layers.{lidx}.{tpath}"
            mlx_t[f"{key}.lora_a"] = a
            mlx_t[f"{key}.lora_b"] = b
            peft_t[f"base_model.model.{key}.lora_A.weight"] = a.T.copy()
            peft_t[f"base_model.model.{key}.lora_B.weight"] = b.T.copy()
            sushi_t[f"blocks.{lidx}.{tpath}.lora_a"] = a
            sushi_t[f"blocks.{lidx}.{tpath}.lora_b"] = b

    save_file(mlx_t, str(mlx_dir / "adapters.safetensors"))
    save_file(peft_t, str(peft_dir / "adapter_model.safetensors"))
    save_file(sushi_t, str(sushi_dir / "adapter.safetensors"))

    exported_targets = sorted({k.split(".", 2)[2].rsplit(".lora_", 1)[0] for k in sushi_t})
    _write_json(
        mlx_dir / "adapter_config.json",
        {
            "fine_tune_type": "lora",
            "num_layers": 2,
            "boundary_layer": 2,
            "lora_parameters": {
                "rank": rank,
                "alpha": alpha,
                "scale": scale,
                "dropout": 0.0,
                "keys": exported_targets,
            },
        },
    )
    _write_json(
        peft_dir / "adapter_config.json",
        {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": str(model_dir),
            "r": rank,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "target_modules": exported_targets,
            "bias": "none",
            "layers_to_transform": layers,
        },
    )
    sushi_meta = build_sushi_lora_metadata(
        base_model=str(model_dir),
        boundary_layer=2,
        rank=rank,
        alpha=alpha,
        scale=scale,
        adapter_layers=layers,
        is_restricted_layers=False,
        targets=exported_targets,
        sushi_safetensors_path=sushi_dir / "adapter.safetensors",
        model_type=model_type,
        objective="sft",
        train_full_suffix=False,
        has_loop=False,
    )
    _write_json(sushi_dir / "adapter_config.json", sushi_meta)

    cfg = RunConfig(
        model=str(model_dir),
        data="train.jsonl",
        output_dir=str(run),
        objective="sft",
        backend="mlx",
        quant_mode=quant_mode,
        boundary_layer=2,
        lora_rank=rank,
        lora_alpha=alpha,
    )
    cfg.save(run / "run_config.json")

    manifest = {
        "peft_dir": str(peft_dir),
        "mlx_adapter_dir": str(mlx_dir),
        "sushi_adapter_dir": str(sushi_dir),
        "num_lora_tensors": len(peft_t),
        "native_text_adapter": True,
        "sushi_compatible": bool(sushi_meta["sushi_compatible"]),
    }
    verify.seal_export(exp, cfg, manifest)
    _write_json(run / "export_manifest.json", manifest)
    _write_json(run / "status.json", {"state": "completed", "step": 2, "updated_at": 20})
    _write_json(
        run / "questions.json",
        {
            "id": "qwen4_bank",
            "train_count": 4,
            "rows": [
                {"id": "q1", "prompt": "P1", "answer": "a1", "overlap": False},
                {"id": "q2", "prompt": "P2", "answer": "a2", "overlap": False},
            ],
        },
    )
    with (run / "events.jsonl").open("w") as f:
        for step in (0, 2):
            f.write(
                json.dumps(
                    {
                        "ts": 10 + step,
                        "event": "validation",
                        "step": step,
                        "questions": [
                            {"exact": True, "nll": 0.4},
                            {"exact": bool(step), "nll": 1.2 if not step else 0.7},
                        ],
                    }
                )
                + "\n"
            )
    return run, model_dir


def test_qwen4_14_targets_and_missing_safetensors_non_crash(tmp_path: Path):
    assert len(QWEN4_SUSHI_LORA_TARGETS) == 14
    assert "mlp.shared_expert_gate" in QWEN4_SUSHI_LORA_TARGETS
    assert "mlp.gate" in QWEN4_SUSHI_LORA_TARGETS

    # Missing adapter.safetensors (e.g. train_full_suffix=True or lora_rank=0) must NOT raise FileNotFoundError!
    missing_sf = tmp_path / "sushi_adapter" / "adapter.safetensors"
    meta_full = build_sushi_lora_metadata(
        base_model="beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw",
        boundary_layer=20,
        rank=16,
        alpha=32.0,
        scale=2.0,
        adapter_layers=[],
        is_restricted_layers=False,
        targets=[],
        sushi_safetensors_path=missing_sf,
        model_type="qwen4_moe",
        objective="sft",
        train_full_suffix=True,
        has_loop=False,
    )
    assert meta_full["adapter_sha256"] is None
    assert meta_full["sushi_compatible"] is False

    meta_zero_rank = build_sushi_lora_metadata(
        base_model="beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw",
        boundary_layer=20,
        rank=0,
        alpha=0.0,
        scale=0.0,
        adapter_layers=[],
        is_restricted_layers=False,
        targets=[],
        sushi_safetensors_path=missing_sf,
        model_type="qwen4_moe",
        objective="looped_sft",
        train_full_suffix=False,
        has_loop=True,
    )
    assert meta_zero_rank["adapter_sha256"] is None
    assert meta_zero_rank["sushi_compatible"] is False


def test_verify_inspect_export_qwen4_and_tamper_refusals(tmp_path: Path):
    studio = JobSupervisor(tmp_path)
    run, model_dir = _build_qwen4_run_fixture(studio)

    info = verify.inspect_export(run, model_dir=model_dir)
    assert info["sushi_compatible"] is True
    assert info["unsupported_sushi_targets"] == []
    assert "Sushi --lora on Qwen4" in info["deployment"]

    # Unsupported target marks sushi_compatible=False cleanly.
    run_bad, model_bad = _build_qwen4_run_fixture(
        studio,
        name="qwen4_bad_target",
        targets=["mlp.shared_expert.down_proj", "self_attn.indexer.index_qk_proj"],
    )
    info_bad = verify.inspect_export(run_bad, model_dir=model_bad)
    assert info_bad["sushi_compatible"] is False
    assert info_bad["unsupported_sushi_targets"] == ["self_attn.indexer.index_qk_proj"]

    # Non-Qwen4 model claiming sushi_compatible=True fails closed.
    run_m5, model_m5 = _build_qwen4_run_fixture(studio, name="m5_run", model_type="mistral5")
    info_m5 = verify.inspect_export(run_m5, model_dir=model_m5)
    assert info_m5["sushi_compatible"] is False
    sushi_cfg_path = run_m5 / "exported_adapters" / "sushi_adapter" / "adapter_config.json"
    tampered = json.loads(sushi_cfg_path.read_text())
    tampered["sushi_compatible"] = True
    _write_json(sushi_cfg_path, tampered)
    # Reseal export_manifest so outer file hash matches and inner arch check fires.
    manifest_m5 = json.loads((run_m5 / "export_manifest.json").read_text())
    cfg_m5 = RunConfig.load(run_m5 / "run_config.json")
    verify.seal_export(run_m5 / "exported_adapters", cfg_m5, manifest_m5)
    _write_json(run_m5 / "export_manifest.json", manifest_m5)
    with pytest.raises(ValueError, match="non-Qwen4"):
        verify.inspect_export(run_m5, model_dir=model_m5)


def test_deployment_plan_and_lab_promote_qwen4_sushi_final_and_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    studio = JobSupervisor(tmp_path)
    run, model_dir = _build_qwen4_run_fixture(studio)

    fake_sushi = tmp_path / "fake_sushi"
    fake_sushi.write_text("#!/bin/sh\necho '  --serve --model --host --port --ctx-size --lora'\n")
    fake_sushi.chmod(0o755)
    monkeypatch.setattr(deployment, "executable", lambda name: str(fake_sushi))

    # 1. Final export deployment plan succeeds when `--lora` is in `flags(binary)`.
    monkeypatch.setattr(
        deployment,
        "flags",
        lambda _b: {"--serve", "--model", "--host", "--port", "--ctx-size", "--max-concurrent", "--no-mtp", "--lora"},
    )
    argv_final, planned_final = deployment.plan(
        studio,
        {"runner": "sushi", "source": "final", "run_dir": str(run), "port": 18080, "context": 4096},
    )
    assert "--lora" in argv_final and "--lora" in planned_final["command"]
    assert str(run / "exported_adapters" / "sushi_adapter") in planned_final["command"]

    # 2. Old Sushi binary lacking `--lora` fails closed!
    monkeypatch.setattr(
        deployment,
        "flags",
        lambda _b: {"--serve", "--model", "--host", "--port", "--ctx-size", "--loop"},
    )
    with pytest.raises(ValueError, match="--lora"):
        deployment.plan(
            studio,
            {"runner": "sushi", "source": "final", "run_dir": str(run), "port": 18080, "context": 4096},
        )

    # Restore `--lora` flag support for active registry promotion + launch test.
    monkeypatch.setattr(
        deployment,
        "flags",
        lambda _b: {"--serve", "--model", "--host", "--port", "--ctx-size", "--lora"},
    )

    # 3. Held-out native `mlx` evaluation + cross-format promotion to `format="sushi"`!
    mlx_sf = run / "exported_adapters" / "mlx_adapter" / "adapters.safetensors"
    mlx_sha = hashlib.sha256(mlx_sf.read_bytes()).hexdigest()
    eval_job = run / "evaluations" / "001"
    eval_job.mkdir(parents=True)
    _write_json(
        eval_job / "status.json",
        {"request": {"dataset": "holdout.jsonl"}, "state": "completed", "id": "001"},
    )
    _write_json(
        eval_job / "report.json",
        {
            "scores": {"final": {"count": 2, "exact": 2, "sha256": mlx_sha}},
            "rows": 2,
            "digest": "holdout_digest",
            "overlap": False,
        },
    )

    mat = lab.handle(studio, "matrix", {"runs": [str(run)], "rules": {"require_test": True}})["runs"][0]
    assert not mat["blocked"] and mat["heldout"]["passed"]
    promo_body = {
        "run": str(run),
        "previous": None,
        "format": "sushi",
        "rules": {"require_test": True},
        "step": mat["step"],
        "bank": mat["bank"],
        "updated": mat["updated"],
        "heldout": mat["heldout"],
    }
    rel = lab.handle(studio, "promote", promo_body)
    assert rel["format"] == "sushi"

    # 4. `source="active"` deployment plan binds the promoted Sushi release and verifies its SHA-256!
    argv_active, planned_active = deployment.plan(
        studio,
        {"runner": "sushi", "source": "active", "run_dir": str(run), "port": 18081, "context": 4096},
    )
    assert "--lora" in argv_active and "--lora" in planned_active["command"]
    assert rel["path"] in planned_active["command"]


def test_evaluator_launch_commands_include_sushi_under_stq_quants(tmp_path: Path):
    for qmode in ("stq_270", "stq_4", "stq_175"):
        cfg = RunConfig(
            model="/models/Qwen4-35B-A3B-Sushi-STQ-4bpw",
            data="train.jsonl",
            output_dir=str(tmp_path),
            objective="sft",
            quant_mode=qmode,
        )
        cmds = evaluator.build_engine_launch_commands(
            cfg,
            {
                "native_text_adapter": True,
                "sushi_compatible": True,
                "sushi_adapter_dir": "/runs/qwen4/exported_adapters/sushi_adapter",
            },
            port=18420,
        )
        assert "layerstream_verify" in cmds
        assert "sushi" in cmds
        assert "--lora /runs/qwen4/exported_adapters/sushi_adapter" in cmds["sushi"]
