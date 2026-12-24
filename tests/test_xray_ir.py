"""Adversarial unit tests for `layerstream.xray_ir` (`xray.ir.v1` schema, license allowlist,
Metal-4 MPP vs Metal-3 architecture guard, 0xA5/multi-shape speedup floor, and holdout decontamination).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from layerstream.xray_ir import (
    SOURCE_ENGINE_SPECS,
    HardwareForensicsIR,
    TrajectoryAttemptIR,
    TransformationStepIR,
    VerificationReceiptIR,
    XRayIRValidationError,
    XRayOptimizationRecord,
    build_protected_8gram_index,
    classify_metal_shader_standard,
    convert_kbench_manifest_entry_to_ir,
)


def _valid_record(**overrides) -> XRayOptimizationRecord:
    base = dict(
        record_id="test-rec-001",
        task_id="custom_rmsnorm_vec4_f16",
        domain="metal3_msl",
        arch_applicability="all_apple_silicon",
        source_kind="engine_git_commit",
        source_repo="TensorFold/tensorfold-engine",
        license_spdx="Internal-FirstParty",
        prompt_spec="Optimize `custom_rmsnorm_vec4_f16` on Apple Silicon Metal.",
        baseline_code="kernel void custom_rmsnorm_scalar(device const half* x, device half* y) {}",
        champion_code="kernel void custom_rmsnorm_vec4(device const half4* x, device half4* y, uint tid [[thread_index_in_threadgroup]]) {}",
        champion_dispatch={"threads": [256, 1, 1], "grid": ["M", 1, 1]},
        baseline_forensics=HardwareForensicsIR(
            bottleneck_class="memory_bw_scalar_loads",
            measured_by="metal-xray",
            counters={"occupancy_pct": 50.0, "registers": 32},
        ),
        transformation_plan=[
            TransformationStepIR(op="vectorize_half4", rationale="4x coalesced device loads + simd_sum reduction"),
        ],
        verification=VerificationReceiptIR(
            verifier="metal-xray-abba",
            host_chip="Apple M2 Max",
            canary_0xa5_1x1x1_exact=True,
            prime_ragged_tail_exact=True,
            speedup_median_x=4.85,
            min_shape_speedup_x=1.22,
        ),
    )
    base.update(overrides)
    return XRayOptimizationRecord(**base)


def test_source_engines_include_tensorfold_and_strata():
    engine_ids = {s["engine_id"] for s in SOURCE_ENGINE_SPECS}
    assert "tensorfold" in engine_ids
    assert "strata" in engine_ids
    assert "sushi" in engine_ids
    assert "mlx_serve" in engine_ids
    assert "anemll_forge" in engine_ids


def test_valid_record_renders_sft_and_two_turn_upgrade():
    rec = _valid_record(
        trajectory=[
            TrajectoryAttemptIR(
                attempt_idx=1,
                role="correct_slow_draft",
                code="kernel void custom_rmsnorm_slow(device const half* x, device half* y) {}",
                dispatch_or_flags={"threads": [64, 1, 1], "grid": ["M", 1, 1]},
                verifier_feedback="metal-xray: scalar half loads achieve only 19% DRAM BW (1.18x).",
                speedup_x=1.18,
            )
        ]
    )
    rec.validate()
    sft = rec.render_sft_messages()
    assert len(sft) == 3
    assert "metal-xray" in sft[2]["reasoning_content"]
    assert "```metal" in sft[2]["content"]

    t2 = rec.render_two_turn_upgrade_messages()
    assert t2 is not None and len(t2) == 5
    assert "1.18x" in t2[3]["content"]


def test_adversarial_blocks_metal4_mpp_labeled_as_all_apple_silicon():
    rec = _valid_record(
        champion_code="#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nkernel void mpp_mm() { mpp::tensor_ops::matmul2d op; }",
        domain="metal3_msl",
        arch_applicability="all_apple_silicon",
    )
    with pytest.raises(XRayIRValidationError, match="apple10_m5_metal4_g16"):
        rec.validate()


def test_adversarial_blocks_sealed_holdouts_by_id_symbol_and_8gram(tmp_path: Path):
    # 1. Blocked by dev40 / val_m4_20 task_id
    with pytest.raises(XRayIRValidationError, match="CONTAMINATION BLOCKED"):
        _valid_record(task_id="exl3_moe_prefill_n40").validate()
    with pytest.raises(XRayIRValidationError, match="CONTAMINATION BLOCKED"):
        _valid_record(task_id="s5_ring_sparse_attn_bf16_mtl4").validate()

    # 2. Blocked by renamed task_id that sneaks in a sealed C1-M3 / dev40 function symbol!
    with pytest.raises(XRayIRValidationError, match="symbol"):
        _valid_record(
            task_id="innocent_looking_alias",
            champion_code="kernel void hc_split_sinkhorn_f16(device const half* x) {}",
        ).validate()

    # 3. Blocked by 8-gram code body clone even when BOTH task_id and kernel symbol are renamed!
    holdout_file = tmp_path / "holdout.jsonl"
    secret_body = "float acc0 = 0.0f; float acc1 = 0.0f; for (uint k = lane; k < K_dim; k += 32) { acc0 += float(w[k]) * float(x[k]); }"
    holdout_file.write_text(
        json.dumps({"prompt_messages": [{"role": "user", "content": f"Optimize:\n```metal\nkernel void secret_eval_op() {{ {secret_body} }}\n```"}]}) + "\n",
        encoding="utf-8",
    )
    grams = build_protected_8gram_index([holdout_file])
    sneaky = _valid_record(
        task_id="renamed_clone_task",
        champion_code=f"#include <metal_stdlib>\nusing namespace metal;\nkernel void renamed_clone_op() {{ {secret_body} }}",
    )
    with pytest.raises(XRayIRValidationError, match="8-gram overlap"):
        sneaky.validate(protected_8grams=grams)


def test_adversarial_blocks_unlicensed_and_shape_gaming_and_0xa5_failures():
    with pytest.raises(XRayIRValidationError, match="license"):
        _valid_record(license_spdx="GPL-3.0-only").validate()

    # Fail-closed empty 8-gram index guard & C11 function-symbol guard
    with pytest.raises(XRayIRValidationError, match="fail-closed"):
        _valid_record().validate(protected_8grams=set())

    with pytest.raises(XRayIRValidationError, match="symbol"):
        _valid_record(
            domain="c11",
            champion_code="uint64_t val_varint_count(const uint8_t* p, size_t n) { return 0; }",
        ).validate()

    with pytest.raises(XRayIRValidationError, match="CONTAMINATION BLOCKED"):
        _valid_record(task_id="add_rmsnorm_f16").validate()  # kbench eval26 split!='train' holdout!

    with pytest.raises(XRayIRValidationError, match="0xA5"):
        _valid_record(
            verification=VerificationReceiptIR(
                verifier="kbench-v2-abba",
                host_chip="M2 Max",
                canary_0xa5_1x1x1_exact=False,
                prime_ragged_tail_exact=True,
                speedup_median_x=9.5,
                min_shape_speedup_x=2.0,
            )
        ).validate()

    with pytest.raises(XRayIRValidationError, match="Shape-regression gaming"):
        _valid_record(
            verification=VerificationReceiptIR(
                verifier="kbench-v2-abba",
                host_chip="M2 Max",
                canary_0xa5_1x1x1_exact=True,
                prime_ragged_tail_exact=True,
                speedup_median_x=5.0,
                min_shape_speedup_x=0.65,
            )
        ).validate()


def test_kbench_manifest_direct_conversion_without_llm():
    manifest_row = {
        "task": "absmax_part256_f32",
        "repo": "ggml-org/llama.cpp",
        "license": "MIT",
        "commit": "0a8b29a60760",
        "parent": "583926e3ac2f",
        "baseline": "one thread per partial, serial loop",
        "technique": "256 threadgroups x 256 threads cyclic absmax + simd_max",
        "claim": "+1.1% median MUL_MAT_ID",
        "verified": {"status": "correct", "speedup": 76.713, "min_speedup": 61.629, "host": "MacStudio-2"},
    }
    teacher_txt = (
        "Two-stage cyclic absmax.\n"
        "```metal\n#include <metal_stdlib>\nusing namespace metal;\nkernel void absmax_part256_f32(device const float* x, device float* out, uint tid [[thread_index_in_threadgroup]]) {}\n```\n"
        "```json\n{\"threads\": [256, 1, 1], \"grid\": [256, 1, 1]}\n```\n"
    )
    rec = convert_kbench_manifest_entry_to_ir(
        manifest_row,
        teacher_txt=teacher_txt,
        prompt_spec="Optimize `absmax_part256_f32`.",
        baseline_code="serial loop",
    )
    assert rec.verification.speedup_median_x == pytest.approx(76.713)
    assert rec.arch_applicability == "all_apple_silicon"


def test_metal40_vs_metal41_classification_and_cross_standard_guard():
    m40_code = (
        "#include <metal_stdlib>\n#include <metal_tensor>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace metal;\nusing namespace mpp::tensor_ops;\n"
        "kernel void mm_m40(device const half* X [[buffer(0)]]) {\n"
        "  constexpr auto d = matmul2d_descriptor(64, 32, 16);\n"
        "  matmul2d<d, execution_simdgroups<4>> op;\n}\n"
    )
    m41_code = (
        "#include <metal_stdlib>\n#include <metal_tensor>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace metal;\nusing namespace mpp::tensor_ops;\n"
        "kernel void mm_m41(device const half* X [[buffer(0)]]) {\n"
        "  using layout = matmul2d_cooperative_tensor_layout;\n"
        "  constexpr auto d = matmul2d_descriptor(32, 64, 32);\n"
        "  matmul2d<d, execution_simdgroup> op;\n"
        "  auto c = op.get_destination_cooperative_tensor<half, half, float, int, layout::linear>();\n}\n"
    )
    assert classify_metal_shader_standard(m40_code) == ("metal4.0", "metal4_mpp_msl", "apple10_m5_metal4_g16")
    assert classify_metal_shader_standard(m40_code, portable_apple9_verified=True) == ("metal4.0", "metal4_mpp_msl", "apple9_10_metal4_0")
    assert classify_metal_shader_standard(m41_code) == ("metal4.1", "metal4_1_nax_msl", "apple10_m5_metal4_1_nax")

    # Metal 4.1 code labeled as Metal 4.0 MUST fail validation (prevents macOS 27.3 AIR 2.9 leakage onto macOS 26)!
    with pytest.raises(XRayIRValidationError, match="metal4_1_nax_msl"):
        _valid_record(
            champion_code=m41_code,
            domain="metal4_mpp_msl",
            arch_applicability="apple10_m5_metal4_g16",
        ).validate()

    # Properly labeled Metal 4.1 NAX record validates and emits -std=metal4.1 in <think>
    rec41 = _valid_record(
        task_id="mlp_fused_linear_coop_mtl41",
        champion_code=m41_code,
        domain="metal4_1_nax_msl",
        arch_applicability="apple10_m5_metal4_1_nax",
    )
    rec41.validate()
    think41, _ = rec41.render_concise_think_and_answer()
    assert "-std=metal4.1" in think41


def test_anemll_holdout_ids_and_two_turn_rust_fence_protected():
    from layerstream.xray_ir import normalize_spdx_license

    assert normalize_spdx_license(None, repo_slug="Anemll/anemll-forge") == "MIT"
    with pytest.raises(XRayIRValidationError, match="CONTAMINATION BLOCKED"):
        _valid_record(task_id="hld_m40_i8_hyperconn_down_bias").validate()
    with pytest.raises(XRayIRValidationError, match="symbol"):
        _valid_record(
            domain="rust_safe",
            arch_applicability="arm64_neon_amx",
            champion_code="pub fn eval_pack_kv_sym_i8_gs16(src: &[f32]) -> usize { src.len() }",
        ).validate()

    rec_rs = _valid_record(
        task_id="trn_rust_demo_shortlist",
        domain="rust_safe",
        arch_applicability="arm64_neon_amx",
        baseline_code="pub fn demo_shortlist(a: &[u8]) -> u32 { a.len() as u32 }",
        champion_code="pub fn demo_shortlist(a: &[u8]) -> u32 { a.chunks_exact(8).count() as u32 }",
        champion_dispatch={},
        trajectory=[
            TrajectoryAttemptIR(
                attempt_idx=1,
                role="correct_slow_draft",
                code="pub fn demo_shortlist(a: &[u8]) -> u32 { a.iter().count() as u32 }",
                verifier_feedback="cpu-xray: byte iterator missed u64 SWAR word batching (1.05x).",
                speedup_x=1.05,
            )
        ],
    )
    rec_rs.validate()
    t2_rs = rec_rs.render_two_turn_upgrade_messages()
    assert t2_rs is not None
    assert t2_rs[2]["content"].startswith("```rust\n")


def test_cleanroom_pack_and_stage5_prep_guards(tmp_path: Path):
    import hashlib
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from layerstream.xray_ir import extract_primary_symbols
    from prepare_stage5_anemll_nax_both_adapters import (
        assert_local_endpoint_only,
        prepare_stage5_datasets,
        verify_ds1214_stage4_warmstart,
    )

    # MEDIUM-3: generic/lifetime Rust & C++, Metal attributes, and uint16_t/pointer C return types
    assert "eval_pack_kv_sym_i8_gs16" in extract_primary_symbols("pub fn eval_pack_kv_sym_i8_gs16<'a>(x: &'a [f32]) -> usize {}")
    assert "my_attr_kern" in extract_primary_symbols("kernel [[max_total_threads_per_threadgroup(256)]] void my_attr_kern(device float* y) {}")
    assert "cvt_u16_helper" in extract_primary_symbols("static inline uint16_t cvt_u16_helper(float v) { return 0; }")

    # MEDIUM-1: render_two_turn_upgrade_messages marks Turn-1 supervise=False, reasoning_content=""
    rec_t2 = _valid_record(
        trajectory=[
            TrajectoryAttemptIR(
                attempt_idx=0,
                role="correct_slow_draft",
                code="kernel void custom_rmsnorm_draft(device const half* x) {}",
                verifier_feedback="slow",
                speedup_x=1.1,
            )
        ]
    )
    msgs_t2 = rec_t2.render_two_turn_upgrade_messages()
    assert msgs_t2 is not None
    assert msgs_t2[2]["supervise"] is False and msgs_t2[2]["reasoning_content"] == ""
    assert msgs_t2[4]["supervise"] is True

    # BLOCKER-3: trajectory code & reference_champion_code are checked by decontamination firewall
    hfile = tmp_path / "h_ref.jsonl"
    secret_ref = "int a = 1; int b = 2; int c = a + b; int d = c * 3; int e = d - 4; int f = e + 5; int g = f ^ 6;"
    hfile.write_text(json.dumps({"reference_champion_code": f"void h_fn() {{ {secret_ref} }}"}) + "\n", encoding="utf-8")
    grams_ref = build_protected_8gram_index([hfile])
    assert len(grams_ref) > 0
    with pytest.raises(XRayIRValidationError, match="trajectory\\[0\\]"):
        _valid_record(
            trajectory=[TrajectoryAttemptIR(attempt_idx=0, role="correct_slow_draft", code=f"void leak() {{ {secret_ref} }}")]
        ).validate(protected_8grams=grams_ref)

    # Zero-spend cloud guard fails closed on external paid URLs
    assert_local_endpoint_only("http://127.0.0.1:18422/v1")
    with pytest.raises(RuntimeError, match="ZERO-SPEND GUARD BLOCKED"):
        assert_local_endpoint_only("https://api.deepinfra.com/v1/openai")

    # BLOCKER-4: Tainted Stage-3 warmstart is hard-blocked, while LoopSFT Stage-4 (step=64, state global_step=112) passes
    tainted = tmp_path / "ds1214_stage3_step-000072"
    tainted.mkdir()
    with pytest.raises(RuntimeError, match="tainted Stage-3"):
        verify_ds1214_stage4_warmstart(tainted)

    s4_ckpt = tmp_path / "xray_ds1214_stage4_m5" / "ckpt" / "step-000064"
    (s4_ckpt / "loop").mkdir(parents=True)
    (s4_ckpt / "state.json").write_text(json.dumps({"stage": 4, "stage4_step": 64, "global_step": 112}), encoding="utf-8")
    (s4_ckpt / "loop" / "loop_config.json").write_text(json.dumps({"training": {"step": 64}}), encoding="utf-8")
    ws_ok = verify_ds1214_stage4_warmstart(s4_ckpt, expected_global_step=112)
    assert ws_ok["global_step"] == 112 and ws_ok["step"] == 64

    s4_export = tmp_path / "ds1214_stage4_sushi_wiseft"
    for part, layers in (("core", list(range(24, 36))), ("coda", [36, 37])):
        (s4_export / part).mkdir(parents=True)
        raw_st = f"dummy-{part}".encode("utf-8")
        sha = hashlib.sha256(raw_st).hexdigest()
        (s4_export / part / "adapter.safetensors").write_bytes(raw_st)
        (s4_export / part / "adapter_config.json").write_text(
            json.dumps({
                "adapter_sha256": sha,
                "adapter_layers": layers,
                "rank": 16,
                "targets": ["wq_a", "wq_b", "wkv", "wo_a", "wo_b", "shexp_w1", "shexp_w2", "shexp_w3"],
            }),
            encoding="utf-8",
        )
    (s4_export / "loop.json").write_text(
        json.dumps({
            "lora_rank": 16,
            "source": {"step": 64, "source": "stage4_m5_b20"},
            "adapters": {
                p: {"adapter_sha256": hashlib.sha256(f"dummy-{p}".encode("utf-8")).hexdigest()}
                for p in ("core", "coda")
            },
        }),
        encoding="utf-8",
    )
    assert verify_ds1214_stage4_warmstart(s4_export)["step"] == 64

    # HIGH-4: Fail-closed when 5-suite holdouts are required but historical suites omitted
    fresh_p = repo_root / "data" / "xray_anemll_nax_apple7_train_messages.jsonl"
    holdout_p = repo_root / "benchmarks" / "holdout_anemll_nax_apple7_12" / "holdout_anemll_nax_apple7_12.jsonl"
    assert fresh_p.is_file() and holdout_p.is_file()
    with pytest.raises(RuntimeError, match="FAIL-CLOSED 5-SUITE GATE"):
        prepare_stage5_datasets(
            fresh_messages_jsonl=fresh_p,
            holdout12_jsonl=holdout_p,
            historical_holdouts=[],
            replay_mistral_jsonl=None,
            replay_ds1214_jsonl=None,
            out_dir=tmp_path / "s5_fail",
            tekken_path=None,
            require_full_5suite_holdouts=True,
            write_outputs=False,
        )

    manifest = prepare_stage5_datasets(
        fresh_messages_jsonl=fresh_p,
        holdout12_jsonl=holdout_p,
        historical_holdouts=[],
        replay_mistral_jsonl=None,
        replay_ds1214_jsonl=None,
        out_dir=tmp_path / "s5_out",
        tekken_path=None,
        require_full_5suite_holdouts=False,
        write_outputs=True,
    )
    assert manifest["fresh_rows_count"] == 24
    assert manifest["max_8gram_overlap_vs_holdout12"] <= 0.25
    assert set(manifest["mistral5_stage5_val"]["val_group_ids"]).isdisjoint(
        {
            json.loads(ln)["group_id"]
            for ln in (tmp_path / "s5_out" / "mistral5_stage5_train.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
    )


