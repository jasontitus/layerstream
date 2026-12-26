"""End-to-end tests: multi-shard safetensors streaming, prefix shard purge, SFT/Looped-SFT/DPO, PEFT export, and Live UI Server."""
# ruff: noqa: E402

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file as st_save  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from layerstream.config import CacheConfig, EvalConfig, RunConfig
from layerstream.server import StudioHTTPServer
from layerstream.trainer import LayerStreamTrainer


def _create_multishard_llama_checkpoint(model_dir: Path) -> Path:
    """Create a real 4-layer, 3-shard HuggingFace Llama checkpoint (`untied` embeddings so shard 1 is pure prefix!)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(123)
    cfg = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=320,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(str(model_dir))
    model = LlamaForCausalLM(cfg)
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}

    # Partition into 3 shards:
    # shard 1: embed_tokens + layers 0, 1 (100% frozen prefix when boundary_layer=2!)
    # shard 2: layers 2, 3
    # shard 3: model.norm + lm_head
    s1, s2, s3 = {}, {}, {}
    weight_map: dict[str, str] = {}
    for k, v in sd.items():
        if "embed_tokens" in k or k.startswith(("model.layers.0.", "model.layers.1.")):
            s1[k] = v
            weight_map[k] = "model-00001-of-00003.safetensors"
        elif k.startswith(("model.layers.2.", "model.layers.3.")):
            s2[k] = v
            weight_map[k] = "model-00002-of-00003.safetensors"
        else:
            s3[k] = v
            weight_map[k] = "model-00003-of-00003.safetensors"

    st_save(s1, str(model_dir / "model-00001-of-00003.safetensors"))
    st_save(s2, str(model_dir / "model-00002-of-00003.safetensors"))
    st_save(s3, str(model_dir / "model-00003-of-00003.safetensors"))
    total_size = sum(v.numel() * v.element_size() for v in sd.values())
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2)
    )
    return model_dir


def test_e2e_sft_shard_purge_resume_and_peft_export(tmp_path: Path) -> None:
    model_dir = _create_multishard_llama_checkpoint(tmp_path / "tiny_llama")
    data_file = tmp_path / "train.jsonl"
    rows = [
        {"prompt": "Code for Alpha?", "completion": "alpha-7749"},
        {"prompt": "Code for Beta?", "completion": "beta-9921"},
        {"prompt": "Code for Gamma?", "completion": "gamma-3310"},
        {"prompt": "Code for Delta?", "completion": "delta-5582"},
    ]
    data_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    run_dir = tmp_path / "run_sft"
    cfg = RunConfig(
        model=str(model_dir),
        data=str(data_file),
        output_dir=str(run_dir),
        backend="torch",
        boundary_layer=2,
        pin_suffix_layers=1,  # Exercises two-tier suffix streaming (1 pinned + 1 streamed)!
        quant_mode="gsq_rco",
        rco_target_bpw=3.25,
        objective="sft",
        lora_rank=8,
        lora_alpha=16.0,
        steps=6,
        batch_size=1,
        grad_accum_steps=2,
        learning_rate=3e-3,
        save_every_steps=3,
        cache=CacheConfig(cache_dtype="fp8", stem_ram_cache_gb=0.02),
        eval=EvalConfig(engine="builtin", eval_every_steps=3, compare_generations=False),
    )

    summary = LayerStreamTrainer(cfg).run(resume=False)
    assert summary["state"] == "completed"
    assert summary["step"] == 6

    # Simulate a receiver with only the suffix. Training must leave the local source intact.
    prefix = model_dir / "model-00001-of-00003.safetensors"
    assert prefix.exists()
    prefix.rename(tmp_path / prefix.name)
    assert (model_dir / "model-00002-of-00003.safetensors").exists()
    assert (model_dir / "model-00003-of-00003.safetensors").exists()

    # Verify loss strictly descended and MANIFEST.json + PEFT/MLX/Sushi exports exist
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines() if line.strip()]
    step_losses = [e["loss"] for e in events if e["event"] == "train_step"]
    assert step_losses[-1] < step_losses[0]
    assert (run_dir / "MANIFEST.json").is_file()
    assert (run_dir / "exported_adapters" / "peft" / "adapter_model.safetensors").is_file()
    assert (run_dir / "exported_adapters" / "mlx_adapter" / "adapters.safetensors").is_file()
    assert (run_dir / "exported_adapters" / "sushi_adapter" / "fused_pairs_bf16.safetensors").is_file()

    # Verify structural parity guard on --resume: changing lora_rank raises ValueError!
    bad_cfg = RunConfig.load(run_dir / "run_config.json")
    bad_cfg.lora_rank = 16
    bad_cfg.steps = 8
    with pytest.raises(ValueError, match="structural config changed"):
        LayerStreamTrainer(bad_cfg).run(resume=True)

    # Valid resume from step 6 -> step 8 reuses the packed boundary cache even with shard 1 purged!
    good_cfg = RunConfig.load(run_dir / "run_config.json")
    good_cfg.steps = 8
    resumed = LayerStreamTrainer(good_cfg).run(resume=True)
    assert resumed["state"] == "completed"
    assert resumed["step"] == 8


def test_e2e_looped_sft_zero_lora_and_dpo(tmp_path: Path) -> None:
    model_dir = _create_multishard_llama_checkpoint(tmp_path / "llama_loop")

    # 1. Qwen4-style Pure Zero-LoRA Looped-Depth SFT (lora_rank=0) + Dual Progressive Margin + Multi-Depth Eval
    sft_file = tmp_path / "loop.jsonl"
    sft_file.write_text(
        "\n".join(
            json.dumps({"prompt": f"Q{i}:", "completion": "thinking trace result 42"}) for i in range(4)
        )
        + "\n"
    )
    loop_cfg = RunConfig(
        model=str(model_dir),
        data=str(sft_file),
        output_dir=str(tmp_path / "run_loop_zero_lora"),
        backend="torch",
        boundary_layer=1,
        loop_core_span="1-2",
        freeze_readout_layers=1,
        objective="looped_sft",
        lora_rank=0,  # Pure zero-LoRA workspace-entry recurrence bridge!
        max_train_passes=3,
        prog_margin_w=0.5,
        anchor_dropout=0.5,
        steps=4,
        batch_size=1,
        grad_accum_steps=1,
        learning_rate=2e-3,
        eval=EvalConfig(engine="builtin", eval_every_steps=2, compare_generations=False, loop_eval_depths=[1, 2, 3]),
    )
    loop_sum = LayerStreamTrainer(loop_cfg).run()
    assert loop_sum["state"] == "completed"
    depth_sweep = loop_sum["eval_report"]["builtin"]["depth_sweep"]
    assert "T=1" in depth_sweep and "T=2" in depth_sweep and "T=3" in depth_sweep
    assert "anchor_only_T=2" in depth_sweep

    # 2. DPO Preference Optimization with one-time cached reference logprobs + custom_cmd eval
    dpo_file = tmp_path / "dpo.jsonl"
    dpo_file.write_text(
        "\n".join(
            json.dumps({"prompt": f"Task {i}", "chosen": "clean verified answer", "rejected": "broken spam spam"})
            for i in range(3)
        )
        + "\n"
    )
    dpo_cfg = RunConfig(
        model=str(model_dir),
        data=str(dpo_file),
        output_dir=str(tmp_path / "run_dpo"),
        backend="torch",
        boundary_layer=2,
        objective="dpo",
        lora_rank=4,
        steps=4,
        batch_size=1,
        grad_accum_steps=1,
        learning_rate=3e-3,
        eval=EvalConfig(
            engine="custom_cmd",
            compare_generations=False,
            custom_command='python3 -c "import json, pathlib; pathlib.Path(r\'{out}/scorecard.json\').write_text(json.dumps({{\'acc\': 0.92}}))"',
        ),
    )
    dpo_sum = LayerStreamTrainer(dpo_cfg).run()
    assert dpo_sum["state"] == "completed"
    assert dpo_sum["eval_report"]["external"]["scorecard"] == {"acc": 0.92}


def test_observatory_web_ui_http_and_sse_endpoints(tmp_path: Path) -> None:
    sample_data = tmp_path / "sample.jsonl"
    sample_data.write_text(json.dumps({"prompt": "Hello", "completion": "World"}) + "\n")

    srv = StudioHTTPServer(("127.0.0.1", 0), workspace_dir=tmp_path)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1. Serve Observatory HTML UI (extract injected CSRF token!)
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert "LayerStream Observatory" in html
            m_tok = re.search(r'<meta name="layerstream-token" content="([^"]+)">', html)
            assert m_tok is not None
            csrf_tok = m_tok.group(1)

        # 1b. Adversarial CSRF / Drive-By Browser RCE block: text/plain or missing token -> 403 Forbidden!
        req_forbid = urllib.request.Request(
            f"{base}/api/plan",
            data=json.dumps({"model": "deepseek-v4.1-1017"}).encode(),
            headers={"Content-Type": "text/plain", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_forbid, timeout=5)
        assert exc_info.value.code == 403

        auth_headers = {"Content-Type": "application/json", "X-LayerStream-Token": csrf_tok}

        # 2. Hardware + presets API
        with urllib.request.urlopen(f"{base}/api/hardware", timeout=5) as r:
            hw = json.loads(r.read().decode("utf-8"))
            assert "hardware" in hw and len(hw["presets"]) >= 6

        # 3. Live 64 GB Fit Plan API for DeepSeek-V4.1-1017
        req_plan = urllib.request.Request(
            f"{base}/api/plan",
            data=json.dumps({"model": "deepseek-v4.1-1017", "target_memory_gb": 64, "cache_dtype": "fp8"}).encode(),
            headers=auth_headers,
            method="POST",
        )
        with urllib.request.urlopen(req_plan, timeout=5) as r:
            plan_res = json.loads(r.read().decode("utf-8"))
            assert plan_res["plan"]["fits_in_memory"] is True

        # 4. Data Supervision Preview API
        req_prev = urllib.request.Request(
            f"{base}/api/preview-data",
            data=json.dumps({"data": str(sample_data), "objective": "sft"}).encode(),
            headers=auth_headers,
            method="POST",
        )
        with urllib.request.urlopen(req_prev, timeout=5) as r:
            prev_res = json.loads(r.read().decode("utf-8"))
            assert prev_res["dataset"]["train_count"] == 1

        # 5. Live SSE stream snapshot (`?once=1`)
        with urllib.request.urlopen(f"{base}/api/events?once=1", timeout=5) as r:
            sse_raw = r.read().decode("utf-8")
            assert sse_raw.startswith("data: ")
            sse_json = json.loads(sse_raw.removeprefix("data: ").strip())
            assert "hardware" in sse_json and "runs" in sse_json

        # 6. Cross-site GET/SSE guard: Sec-Fetch-Site: cross-site or foreign Origin -> 403 Forbidden!
        for url, hdrs in (
            (f"{base}/api/runs", {"Sec-Fetch-Site": "cross-site"}),
            (f"{base}/api/events?once=1", {"Sec-Fetch-Site": "cross-site"}),
            (f"{base}/api/hardware", {"Origin": "https://evil.example"}),
        ):
            req_cs = urllib.request.Request(url, headers=hdrs, method="GET")
            with pytest.raises(urllib.error.HTTPError) as cs_err:
                urllib.request.urlopen(req_cs, timeout=5)
            assert cs_err.value.code == 403

        # 7. Path traversal / unknown run on GET returns 400 (never 500 Internal Server Error!)
        for bad_get in (
            f"{base}/api/run?run_dir=../../etc/passwd",
            f"{base}/api/events?run_dir=../outside&once=1",
        ):
            with pytest.raises(urllib.error.HTTPError) as trav_err:
                urllib.request.urlopen(bad_get, timeout=5)
            assert trav_err.value.code == 400

        # 8. Static security headers & /static/index.html tokenless-shell block
        with urllib.request.urlopen(f"{base}/static/studio.js", timeout=5) as r_static:
            assert r_static.headers.get("X-Content-Type-Options") == "nosniff"
            assert r_static.headers.get("X-Frame-Options") == "DENY"
            assert r_static.headers.get("Cache-Control") == "no-store"
            assert "default-src 'self'" in (r_static.headers.get("Content-Security-Policy") or "")
        with pytest.raises(urllib.error.HTTPError) as idx_err:
            urllib.request.urlopen(f"{base}/static/index.html", timeout=5)
        assert idx_err.value.code == 404

        # 9. Non-object JSON, NaN constants, extra dispatch path segments, and truthy-zero / bool params
        req_extra = urllib.request.Request(
            f"{base}/api/autotune/plan/extra",
            data=b"{}",
            headers=auth_headers,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as extra_err:
            urllib.request.urlopen(req_extra, timeout=5)
        assert extra_err.value.code == 404

        for raw_bad in (
            b"[]",
            b"null",
            b'"string"',
            b"123",
            b'{"model":"deepseek-v4.1-1017","target_memory_gb":NaN}',
            json.dumps({"model": "deepseek-v4.1-1017", "batch_size": 0}).encode(),
            json.dumps({"model": "deepseek-v4.1-1017", "target_memory_gb": 0}).encode(),
            json.dumps({"model": "deepseek-v4.1-1017", "max_seq_len": 0}).encode(),
            json.dumps({"model": "deepseek-v4.1-1017", "rco_target_bpw": 0}).encode(),
            json.dumps({"model": "deepseek-v4.1-1017", "batch_size": True}).encode(),
            json.dumps({"model": "deepseek-v4.1-1017", "target_memory_gb": -8}).encode(),
        ):
            req_bad = urllib.request.Request(
                f"{base}/api/plan", data=raw_bad, headers=auth_headers, method="POST"
            )
            with pytest.raises(urllib.error.HTTPError) as bad_err:
                urllib.request.urlopen(req_bad, timeout=5)
            assert bad_err.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_e2e_mlx_backend_sft_and_mixed_rco(tmp_path: Path) -> None:
    from layerstream.backends import _mlx_runtime_usable

    if not _mlx_runtime_usable():
        pytest.skip("MLX Metal runtime unavailable in headless/sandboxed environment")

    model_dir = _create_multishard_llama_checkpoint(tmp_path / "mlx_llama")
    data_file = tmp_path / "mlx_train.jsonl"
    data_file.write_text(
        "\n".join(json.dumps({"prompt": f"Item {i}:", "completion": f"Value-{i * 7}"}) for i in range(4)) + "\n"
    )
    cfg = RunConfig(
        model=str(model_dir),
        data=str(data_file),
        output_dir=str(tmp_path / "run_mlx"),
        backend="mlx",
        boundary_layer=2,
        quant_mode="gsq_rco",
        rco_target_bpw=3.5,
        objective="sft",
        lora_rank=4,
        steps=4,
        batch_size=1,
        grad_accum_steps=1,
        learning_rate=3e-3,
        eval=EvalConfig(engine="builtin", eval_every_steps=2, compare_generations=False),
    )
    res = LayerStreamTrainer(cfg).run()
    assert res["state"] == "completed"
    assert (tmp_path / "run_mlx" / "exported_adapters" / "mlx_adapter" / "adapters.safetensors").is_file()
    assert (tmp_path / "run_mlx" / "exported_adapters" / "peft" / "adapter_model.safetensors").is_file()

