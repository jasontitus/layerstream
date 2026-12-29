"""Unit tests for Stage-Next Metal 3.1 / 4.0 / 4.1 + CPU-XRay anti-mistake guardrails."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from layerstream.mistral5_tekken import IGNORE_INDEX, TEKKEN_V15_PATTERN, TekkenV15Tokenizer  # noqa: E402


def _load_script_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = _load_script_module("prepare_stage_next_metal_training", "scripts/prepare_stage_next_metal_training.py")
runner = _load_script_module("run_stage_next_mistral5_and_ds1214", "scripts/run_stage_next_mistral5_and_ds1214.py")
ds_runner = _load_script_module("run_stage_next_ds1214_b20", "scripts/run_stage_next_ds1214_b20.py")
cpu_gen = _load_script_module("generate_cpp20_rust_cpu_traces", "scripts/generate_cpp20_rust_cpu_traces.py")
cpu_eval = _load_script_module("eval_cpu_xray_holdout12_k8", "scripts/eval_cpu_xray_holdout12_k8.py")
comp_eval = _load_script_module("eval_stage_next_vs_baseline", "scripts/eval_stage_next_vs_baseline.py")


def _make_byte_complete_tekken() -> TekkenV15Tokenizer:
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 14, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 15, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 32, "token_str": "[ARGS]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": True},
        {"rank": 35, "token_str": "[/THINK]", "is_control": True},
        {"rank": 38, "token_str": "[MODEL_SETTINGS]", "is_control": True},
        {"rank": 39, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
    ]
    vocab = [
        {"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii")}
        for b in range(256)
    ]
    return TekkenV15Tokenizer.from_dict({
        "config": {
            "version": "v15",
            "default_vocab_size": 1256,
            "default_num_special_tokens": 1000,
            "pattern": TEKKEN_V15_PATTERN,
        },
        "special_tokens": specials,
        "vocab": vocab,
    })


def test_unwrap_stringified_prompt_list_lossless():
    orig_list = [
        {"role": "system", "content": prep.KBENCH_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Optimize this Metal kernel.\n\nOperation: RMSNorm.\n\nCurrent kernel (correct but slow):\n```metal\nkernel void f() {}\n```",
        },
    ]
    poisoned = f"{orig_list!r}\n\nTarget Hardware & Language Standard: **Apple M5 Max (-std=metal4.0)**."
    sys_txt, usr_txt = prep.unwrap_stringified_prompt_list(poisoned)
    assert sys_txt == prep.KBENCH_SYSTEM_PROMPT
    assert not usr_txt.lstrip().startswith("[{")
    assert "\n\nOperation: RMSNorm." in usr_txt
    assert "\\nOperation:" not in usr_txt


def test_three_way_prompt_to_isa_contract_including_lowbit_m41_formats():
    base_user = (
        "Optimize this Metal kernel for an LLM inference engine.\n\n"
        "Operation: Matmul C = A * B.\n\n"
        "Current kernel (correct but slow):\n```metal\nkernel void mm() {}\n```"
    )
    m3_code = (
        "```metal\n#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void mm(device const half* a [[buffer(0)]], device half* c [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
        "    simdgroup_half8x8 tile;\n    c[gid] = a[gid];\n" + ("    // vector body padding\n" * 6) + "}\n```\n\n"
        '```json\n{"threads": [128, 1, 1], "grid": ["1", "1", "1"]}\n```'
    )
    m40_code = (
        "```metal\n#include <metal_stdlib>\n#include <metal_tensor>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace metal;\nusing namespace mpp::tensor_ops;\n"
        "kernel void mm(device half* a [[buffer(0)]], device half* c [[buffer(1)]]) {\n"
        "    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false);\n"
        "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, 32});\n"
        "}\n```\n\n"
        '```json\n{"threads": [128, 1, 1], "grid": ["1", "1", "1"]}\n```'
    )
    m41_fp8_code = (
        "```metal\n#include <metal_stdlib>\n#include <metal_tensor>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace metal;\nusing namespace mpp::tensor_ops;\n"
        "kernel void mm(device half* a [[buffer(0)]], device half* c [[buffer(1)]]) {\n"
        "    // metal_fp8_e4m3_format low-bit NAX format requires macOS 27.3 (-std=metal4.1)\n"
        "    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false);\n"
        "}\n```\n\n"
        '```json\n{"threads": [128, 1, 1], "grid": ["1", "1", "1"]}\n```'
    )

    _, u_m3 = prep.normalize_kbench_prompt_for_domain(base_user, "metal3_msl")
    _, u_m40 = prep.normalize_kbench_prompt_for_domain(base_user, "metal4_mpp_msl")
    _, u_m41 = prep.normalize_kbench_prompt_for_domain(base_user, "metal4_1_nax_msl")

    assert prep.verify_metal_isa_consistency("metal3_msl", u_m3, m3_code) is None
    assert prep.verify_metal_isa_consistency("metal3_msl", u_m3, m40_code) == "metal4_symbol_leaked_into_metal3"
    assert prep.verify_metal_isa_consistency("metal4_mpp_msl", u_m40, m40_code) is None
    # macOS 27.3-only `metal_fp8_e4m3_format` leaked into generic Metal 4.0 prompt MUST fail!
    assert prep.verify_metal_isa_consistency("metal4_mpp_msl", u_m40, m41_fp8_code) == "metal41_only_symbol_leaked_into_metal40"
    # Auto-pragma helper makes `m41_fp8_code` valid for `metal4_1_nax_msl`!
    tagged_m41 = prep.ensure_metal41_pragma_in_answer(m41_fp8_code)
    assert prep.verify_metal_isa_consistency("metal4_1_nax_msl", u_m41, tagged_m41) is None


def test_two_turn_dpo_repair_strips_unclosed_draft_think_and_masks_turn1():
    tk = _make_byte_complete_tekken()
    chosen_ans = (
        "```metal\n#include <metal_stdlib>\n#include <metal_tensor>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace metal;\nusing namespace mpp::tensor_ops;\n"
        "kernel void gemm_m4(device half* a [[buffer(0)]], device half* c [[buffer(1)]]) {\n"
        "    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false);\n"
        "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, 32});\n"
        "}\n```\n\n"
        '```json\n{"threads": [128, 1, 1], "grid": ["1", "1", "1"]}\n```'
    )
    # Simulate a rejected draft that had an unclosed `<think>` preamble before its broken code block!
    rejected_ans = (
        "<think>Unclosed draft monologue that would otherwise break split_assistant_thinking\n"
        "```metal\n#include <metal_stdlib>\nkernel void gemm_m4(half* bad_unqualified_ptr [[buffer(0)]]) {}\n```\n\n"
        '```json\n{"threads": [64, 1, 1], "grid": ["1", "1", "1"]}\n```'
    )
    dpo = [{
        "id": "dpo-test",
        "task_id": "synthetic_train_gemm_m4",
        "domain": "metal4_mpp_msl",
        "prompt": "Optimize this Metal kernel.\n\nCurrent kernel (correct but slow):\n```metal\nkernel void gemm_m4() {}\n```",
        "chosen": chosen_ans,
        "chosen_reasoning": "Fix address space and use matmul2d_descriptor with execution_simdgroups<4> (128 threads).",
        "chosen_speedup_x": 8.5,
        "rejected": rejected_ans,
        "rejected_status": "compile_error",
        "rejected_speedup_x": 0.0,
    }]
    repairs = prep.synthesize_two_turn_dpo_repairs(dpo, frozenset({"dev40_secret"}), frozenset(), set())
    assert len(repairs) == 1
    enc = tk.encode_chat_for_sft(repairs[0]["messages"], reasoning_effort="high")
    assert enc["stop_think_tokens"] == 1
    sup_decoded = tk.decode([tid for tid, y in zip(enc["input_ids"], enc["labels"]) if y != IGNORE_INDEX])
    assert "bad_unqualified_ptr" not in sup_decoded
    assert "matmul2d_descriptor" in sup_decoded


def test_non_metal_code_fence_and_cpux_prefix_decontamination():
    rust_secret = "pub fn secret_holdout_kernel(xs: &[u32]) -> u64 { xs.iter().map(|&v| (v as u64).wrapping_mul(2654435761)).sum() }"
    from layerstream.xray_ir import _code_tokens_for_ngram

    toks = _code_tokens_for_ngram(rust_secret)
    grams = {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}
    msgs = [
        {"role": "user", "content": "Optimize this safe Rust function."},
        {"role": "assistant", "content": f"```rust\n{rust_secret}\n```"},
    ]
    assert prep.is_contaminated("harmless_id", msgs, frozenset(), frozenset(), grams) == "code_8gram_gt_0.40"
    assert prep.is_contaminated("cpux_rs_r5_column_major", [{"role": "user", "content": "hi"}], frozenset({"column_major"}), frozenset(), set()) == "task_id:column_major"
    assert prep.canonical_task_stem("cpux_rs_r5_bswap32_fold") == prep.canonical_task_stem("m4_cpux_go_r2_bswap32_fold")


def test_pure_numpy_f32_wiseft_and_ds1214_core_plus_coda_sha_refresh(tmp_path: Path):
    rng = np.random.default_rng(7)
    a0 = rng.standard_normal((64, 16)).astype(np.float32) * 0.05
    b0 = rng.standard_normal((16, 48)).astype(np.float32) * 0.05
    a1 = a0.copy()
    b1 = (b0 + rng.standard_normal((16, 48)).astype(np.float32) * 0.02).astype(np.float32)

    s1_dir = tmp_path / "s1_exp"
    s4_dir = tmp_path / "s4_exp"
    out_dir = tmp_path / "wise_exp"

    for base_d, ma, mb in ((s1_dir, a0, b0), (s4_dir, a1, b1)):
        for part, lnum in (("core", 28), ("coda", 36)):
            st_p = base_d / part / "adapter.safetensors"
            runner._write_safetensors_f32_pure_numpy(
                st_p,
                {f"blocks.{lnum}.attn.linears.wq_b.lora_a": ma, f"blocks.{lnum}.attn.linears.wq_b.lora_b": mb},
            )
            sha = hashlib.sha256(st_p.read_bytes()).hexdigest()
            (base_d / part / "adapter_config.json").write_text(json.dumps({"adapter_sha256": sha}) + "\n")
        (base_d / "loop.json").write_text(json.dumps({
            "format": "sushi-dsv41-loop-v1",
            "lora_round": "sushi",
            "adapters": {
                "core": {"adapter_sha256": json.loads((base_d / "core/adapter_config.json").read_text())["adapter_sha256"]},
                "coda": {"adapter_sha256": json.loads((base_d / "coda/adapter_config.json").read_text())["adapter_sha256"]},
            },
        }) + "\n")

    rep = ds_runner.export_wiseft_sushi_loop_bundle(
        stage1_export_dir=s1_dir,
        stage4_export_dir=s4_dir,
        out_wiseft_dir=out_dir,
        alpha_new=0.65,
    )
    assert set(rep["parts"].keys()) == {"core", "coda"}
    lj = json.loads((out_dir / "loop.json").read_text())
    for part in ("core", "coda"):
        st_bytes = (out_dir / part / "adapter.safetensors").read_bytes()
        real_sha = hashlib.sha256(st_bytes).hexdigest()
        assert lj["adapters"][part]["adapter_sha256"] == real_sha
        assert json.loads((out_dir / part / "adapter_config.json").read_text())["adapter_sha256"] == real_sha
        assert rep["parts"][part]["max_svd_rel_truncation_err"] < 1e-5


def test_cpp20_rust_16_tasks_disjoint_from_cpu12_holdouts_and_fail_closed(tmp_path: Path):
    assert len(cpu_gen.TARGETED_CPP20_RUST_TASKS) == 16
    assert sum(1 for t in cpu_gen.TARGETED_CPP20_RUST_TASKS if t["lang"] == "cpp20") == 10
    assert sum(1 for t in cpu_gen.TARGETED_CPP20_RUST_TASKS if t["lang"] == "rust") == 6

    ho_p = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/stage2_metal/val_holdout_cpu_xray_12.jsonl")
    try:
        ho_exists = ho_p.is_file()
    except PermissionError:
        ho_exists = False
    if ho_exists:
        cpu_gen.verify_zero_task_contamination([ho_p])

    # Confirm fail-closed contamination detection on BOTH task_id collision AND `prompt`-field 8-gram code overlap!
    poison_ho = tmp_path / "poison.jsonl"
    poison_ho.write_text(json.dumps({"task_id": "cpux_cpp_r1_int8_relu_clip_sum", "prompt": "int x;"}) + "\n")
    with pytest.raises(RuntimeError, match="CONTAMINATION BLOCKED"):
        cpu_gen.verify_zero_task_contamination([poison_ho])

    poison_8gram_ho = tmp_path / "poison_8gram.jsonl"
    poison_8gram_ho.write_text(
        json.dumps({
            "task_id": "unrelated_holdout_id",
            "function_name": "unrelated_holdout_fn",
            "prompt": f"```cpp\n{cpu_gen.TARGETED_CPP20_RUST_TASKS[0]['code'].replace('cpp_int8_relu96_accum', 'secret_fn')}\n```",
        }) + "\n"
    )
    with pytest.raises(RuntimeError, match="8-gram > 0.40"):
        cpu_gen.verify_zero_task_contamination([poison_8gram_ho])


def test_c_cpp_rust_zig_byte_transform_no_dse_and_tail_canary(tmp_path: Path):
    import subprocess

    # Verify locally on clang++ -std=c++20 -O3 that baseline-vs-baseline byte_transform yields ~1.0x (no 0.0003x DSE!)
    # AND catches 1-byte tail overwrite past exp_n into `[exp_n..cap]` 0xA5 canary region!
    task = cpu_gen.TARGETED_CPP20_RUST_TASKS[5]  # cpux_cpp_r3_ident_sanitize_copy (byte_transform)
    fn = task["function"]
    ref_code = task["code"]
    (tmp_path / "bk.cpp").write_text(ref_code.replace(f"{fn}(", f"ref_{fn}(", 1))
    (tmp_path / "bd.cpp").write_text(
        "typedef unsigned long size_t;\n"  # sanity check driver compiles cleanly via extracted remote scorer
    )
    ns: dict[str, object] = {}
    exec(compile(cpu_gen.REMOTE_M4_MINI_SCORER_PY, "<m4mini_scorer>", "exec"), ns)
    make_ref_tu = ns["make_cpp_ref_tu"]
    make_drv = ns["make_cpp_harness"]
    run_abba = ns["run_palindromic_abba_5round"]

    (tmp_path / "base_k.cpp").write_text(make_ref_tu(ref_code, fn))
    (tmp_path / "base_d.cpp").write_text(make_drv(fn, "byte_transform", "base"))
    (tmp_path / "cand_k.cpp").write_text(ref_code)
    (tmp_path / "cand_d.cpp").write_text(make_drv(fn, "byte_transform", "cand"))
    subprocess.run(["clang++", "-std=c++20", "-O3", "base_k.cpp", "base_d.cpp", "-o", "base_bin"], cwd=tmp_path, check=True)
    subprocess.run(["clang++", "-std=c++20", "-O3", "base_k.cpp", "cand_k.cpp", "cand_d.cpp", "-o", "cand_bin"], cwd=tmp_path, check=True)
    subprocess.run(["./cand_bin", "verify"], cwd=tmp_path, check=True)
    abba = run_abba(tmp_path / "base_bin", tmp_path / "cand_bin")
    assert abba["bench_sink_exact"] is True
    assert 0.80 <= abba["wall_speedup_x"] <= 1.25, f"DSE skew remained: {abba}"

    # Verify tail overwrite past `n` into `out[n]` (inside 0xA5 region before 0xEF guard) is caught!
    bad_tail = ref_code.replace("return n;", "out[n] = 0x77; return n;")
    (tmp_path / "bad_k.cpp").write_text(bad_tail)
    subprocess.run(["clang++", "-std=c++20", "-O3", "base_k.cpp", "bad_k.cpp", "cand_d.cpp", "-o", "bad_bin"], cwd=tmp_path, check=True)
    vr = subprocess.run(["./bad_bin", "verify"], cwd=tmp_path, capture_output=True, text=True)
    assert vr.returncode == 2 and "TAIL_CANARY" in vr.stderr

    # Also verify eval_cpu_xray_holdout12_k8's C11 byte_transform & Python AST anti-lru_cache guards!
    ns_eval: dict[str, object] = {}
    exec(compile(cpu_eval.REMOTE_M4_MINI_CPU12_SCORER, "<cpu12_scorer>", "exec"), ns_eval)
    check_py_ast = ns_eval["check_py_ast"]
    assert check_py_ast("import functools\n@functools.lru_cache(None)\ndef f(x): return x") is not None
    assert check_py_ast("def f(x): return __import__('zlib').crc32(x)") is not None
    assert check_py_ast("def f(x: bytes) -> bytes:\n    return x[::-1]\n") is None

    c11_ref = (
        "#include <stddef.h>\n#include <stdint.h>\n"
        "size_t val_base16_encode(const uint8_t *inp, size_t n, uint8_t *out) {\n"
        "    const char *hex = \"0123456789abcdef\";\n"
        "    for (size_t i = 0; i < n; ++i) { uint8_t b = inp[i]; out[2*i] = (uint8_t)hex[b>>4]; out[2*i+1] = (uint8_t)hex[b&15]; }\n"
        "    return n * 2;\n}\n"
    )
    (tmp_path / "c11_bk.c").write_text(ns_eval["make_c_or_cpp_ref_tu"](c11_ref, "val_base16_encode"))
    (tmp_path / "c11_bd.c").write_text(ns_eval["make_c_or_cpp_driver"]("val_base16_encode", "byte_transform", "base", False))
    (tmp_path / "c11_ck.c").write_text(c11_ref)
    (tmp_path / "c11_cd.c").write_text(ns_eval["make_c_or_cpp_driver"]("val_base16_encode", "byte_transform", "cand", False))
    subprocess.run(["clang", "-std=c11", "-O2", "c11_bk.c", "c11_bd.c", "-o", "c11_base"], cwd=tmp_path, check=True)
    subprocess.run(["clang", "-std=c11", "-O2", "c11_bk.c", "c11_ck.c", "c11_cd.c", "-o", "c11_cand"], cwd=tmp_path, check=True)
    subprocess.run(["./c11_cand", "verify"], cwd=tmp_path, check=True)
    abba_c11 = ns_eval["run_abba"](["./c11_base", "bench"], ["./c11_cand", "bench"], tmp_path)
    assert abba_c11["bench_sink_exact"] is True
    assert 0.80 <= abba_c11["wall_speedup_x"] <= 1.25, f"C11 DSE skew remained: {abba_c11}"


def test_cpu12_k1_to_k8_scaling_curve_monotonic_win_and_geomean():
    tids = ["t1", "t2", "t3", "t4"]
    scores = {
        "t1": {0: {"status": "correct", "wall_speedup_x": 2.0}, 1: {"status": "correct", "wall_speedup_x": 4.0}},
        "t2": {0: {"status": "compile_error", "wall_speedup_x": 0.0}, 1: {"status": "correct", "wall_speedup_x": 3.0}},
        "t3": {0: {"status": "incorrect", "wall_speedup_x": 0.0}, 1: {"status": "incorrect", "wall_speedup_x": 0.0}, 3: {"status": "correct", "wall_speedup_x": 5.0}},
        "t4": {0: {"status": "compile_error", "wall_speedup_x": 0.0}},
    }
    repairs = {"t4": {"status": "correct", "wall_speedup_x": 2.5}}
    curve = cpu_eval.compute_cpu12_scaling_curve(tids, scores, repairs, min_speedup_margin=1.10, ks=(1, 2, 4))
    assert curve["k=1"]["verified_fast_at_k"] == 1
    assert curve["k=1"]["verified_fast_with_1t_repair_at_k"] == 2
    assert curve["k=2"]["verified_fast_at_k"] == 2
    assert curve["k=4"]["verified_fast_at_k"] == 3
    assert curve["k=4"]["geomean_fleet_12task_wall_speedup_x"] > curve["k=2"]["geomean_fleet_12task_wall_speedup_x"] > curve["k=1"]["geomean_fleet_12task_wall_speedup_x"]


def test_comparative_kbench_scaling_curve_and_stock_vs_stagenext_deltas(tmp_path: Path):
    st_p1 = tmp_path / "st_p1.jsonl"
    st_ex = tmp_path / "st_ex.jsonl"
    ad_p1 = tmp_path / "ad_p1.jsonl"
    ad_rep = tmp_path / "ad_rep.jsonl"
    ad_ex = tmp_path / "ad_ex.jsonl"

    st_p1.write_text(
        json.dumps({"task_id": "k1", "sample_idx": 0, "status": "correct", "speedup": 2.0, "min_speedup": 1.0}) + "\n"
        + json.dumps({"task_id": "k2", "sample_idx": 0, "status": "compile_error", "speedup": 0.0}) + "\n"
    )
    st_ex.write_text(
        json.dumps({"task_id": "k2", "sample_idx": 1, "status": "incorrect", "speedup": 0.0}) + "\n"
    )

    ad_p1.write_text(
        json.dumps({"task_id": "k1", "sample_idx": 0, "status": "correct", "speedup": 5.0, "min_speedup": 1.0}) + "\n"
        + json.dumps({"task_id": "k2", "sample_idx": 0, "status": "compile_error", "speedup": 0.0}) + "\n"
    )
    ad_rep.write_text(
        json.dumps({"task_id": "k2", "sample_idx": 0, "status": "correct", "speedup": 3.0, "min_speedup": 1.0}) + "\n"
    )
    ad_ex.write_text(
        json.dumps({"task_id": "k2", "sample_idx": 1, "status": "correct", "speedup": 4.0, "min_speedup": 1.0}) + "\n"
    )

    st_curve = comp_eval.build_kbench_scaling_curve(st_p1, st_ex, None, margin=1.15, total_n=2, ks=(1, 2), timing_hardware="M5 Max")
    ad_curve = comp_eval.build_kbench_scaling_curve(ad_p1, ad_ex, ad_rep, margin=1.15, total_n=2, ks=(1, 2), timing_hardware="M5 Max")
    deltas = comp_eval.compute_suite_deltas(st_curve, ad_curve)

    assert deltas["k=1"]["delta_with_1t_repair_pp"] == 50.0
    assert deltas["k=2"]["delta_verified_fast_pp"] == 50.0
    assert deltas["k=2"]["stage_next_fleet_geomean_wall_speedup_x"] > deltas["k=2"]["stock_fleet_geomean_wall_speedup_x"]

    # Regression tests for HIGH-1 (missing pass1 task + missing sample_idx=1 must not leak sample_idx=2 into k=2 or inflate geomean),
    # BLOCKER-1 (_scores_match_generations response_sha256 parity), BLOCKER-2 (unclosed <think>/[THINK] sanitization), & LOW-1 (min_speedup=0.0):
    p1_gap = tmp_path / "p1_gap.jsonl"
    ex_gap = tmp_path / "ex_gap.jsonl"
    p1_gap.write_text(json.dumps({"task_id": "t_a", "sample_idx": 0, "status": "correct", "speedup": 4.0, "min_speedup": 1.0}) + "\n")
    # t_a has sample_idx=2 (k=4 bucket), NOT sample_idx=1 (k=2 bucket); t_b is missing from pass1 entirely; t_c has min_speedup=0.0!
    ex_gap.write_text(
        json.dumps({"task_id": "t_a", "sample_idx": 2, "status": "correct", "speedup": 16.0, "min_speedup": 1.0}) + "\n"
        + json.dumps({"task_id": "t_b", "sample_idx": 1, "status": "correct", "speedup": 9.0, "min_speedup": 1.0}) + "\n"
        + json.dumps({"task_id": "t_c", "sample_idx": 1, "status": "correct", "speedup": 8.0, "min_speedup": 0.0}) + "\n"
    )
    gap_curve = comp_eval.build_kbench_scaling_curve(
        p1_gap,
        ex_gap,
        None,
        margin=1.15,
        total_n=4,
        ks=(1, 2, 4),
        timing_hardware="M2 Max",
        task_ids=["t_a", "t_b", "t_c", "t_d"],
    )
    # At k=2: t_a sees ONLY sample 0 (4.0x, NOT sample 2's 16.0x!), t_b sees sample 1 (9.0x), t_c rejected due to min_speedup=0.0, t_d=1.0x -> (4*9*1*1)**(1/4) = sqrt(6) = 2.4495
    assert gap_curve["k=2"]["verified_fast_at_k"] == 2
    assert abs(gap_curve["k=2"]["geomean_fleet_wall_speedup_x"] - float((4.0 * 9.0 * 1.0 * 1.0) ** 0.25)) < 1e-3
    assert gap_curve["k=4"]["median_winner_wall_speedup_x"] == 12.5  # median(16.0, 9.0)

    # Verify _scores_match_generations rejects stale scores.jsonl when response_sha256 changes
    gp = tmp_path / "gen.jsonl"
    sp = tmp_path / "sc.jsonl"
    sump = tmp_path / "sum.json"
    gp.write_text(json.dumps({"task_id": "t1", "sample_idx": 0, "response_sha256": "sha_new"}) + "\n")
    sp.write_text(json.dumps({"task_id": "t1", "sample_idx": 0, "response_sha256": "sha_old"}) + "\n")
    sump.write_text(json.dumps({"n_infra_errors": 0}) + "\n")
    assert comp_eval._scores_match_generations(gp, sp, sump) is False
    sp.write_text(json.dumps({"task_id": "t1", "sample_idx": 0, "response_sha256": "sha_new"}) + "\n")
    assert comp_eval._scores_match_generations(gp, sp, sump) is True

    # Verify unclosed <think> / [THINK] stripping on Turn-1 drafts prevents Sushi HTTP 400 InvalidMistral5Input
    cleaned_draft = cpu_eval.sanitize_turn1_assistant_draft("[THINK]Unclosed reasoning before fence\n```metal\nkernel void f() {}\n```")
    assert "[THINK]" not in cleaned_draft and "[/THINK]" not in cleaned_draft and "kernel void f()" in cleaned_draft
    trunc_only = cpu_eval.sanitize_turn1_assistant_draft("<think>Hit max_tokens inside reasoning without ever opening fence")
    assert "<think>" not in trunc_only and "truncated" in trunc_only


def test_cooperative_gpu_lock_queue_waiter_detection_and_holder_filtering(tmp_path: Path):
    import os

    coop = _load_script_module("gpu_lock_coop", "scripts/gpu_lock_coop.py")
    lock_d = tmp_path / "sushi-gpu.lock.d"
    queue_d = tmp_path / "sushi-gpu.lock.d.queue"
    queue_d.mkdir(parents=True)

    my_pid = os.getpid()
    # Ticket 1: already served ("done") -> ignored
    (queue_d / "1").symlink_to("done")
    # Ticket 2: dead PID -> ignored
    (queue_d / "2").symlink_to("99999999 train:mlxtrainer-m5-stagenext-val-m4-20:0:99999999")
    # Ticket 3: our own Stage-4 job -> ignored
    (queue_d / "3").symlink_to(f"{my_pid} train:mlxtrainer-m5-ds1214-stage4:0:{my_pid}")
    # Ticket 4: background eigen-swa-ab -> ignored
    (queue_d / "4").symlink_to(f"{my_pid} train:mlxtrainer-layerstream-eigen-swa-ab:0:{my_pid}")

    assert coop.detect_pending_gpu_lock_waiters(queue_d) == []

    # Ticket 5: live external `m5-stagenext-val-m4-20` scorer -> MUST trigger cooperative yield!
    (queue_d / "5").symlink_to(f"{my_pid} train:mlxtrainer-m5-stagenext-val-m4-20:0:{my_pid}")
    waiters = coop.detect_pending_gpu_lock_waiters(queue_d)
    assert len(waiters) == 1
    assert "ticket=5" in waiters[0] and "m5-stagenext-val-m4-20" in waiters[0]

    # Verify holder detection via symlinked holder dir (`gpu-lock.sh` layout)
    holder_dir = tmp_path / "sushi-gpu.lock.d.holder.ABC123"
    holder_dir.mkdir()
    (holder_dir / "owner").write_text(f"train:mlxtrainer-m5-stagenext-val-m4-20:0:{my_pid} 2026-12-23 08:15:00\n")
    (holder_dir / "pid").write_text(f"{my_pid}\n")
    lock_d.symlink_to(holder_dir)
    owner, hpid = coop.current_gpu_lock_holder(lock_d)
    assert owner == f"train:mlxtrainer-m5-stagenext-val-m4-20:0:{my_pid}"
    assert hpid == my_pid

    # HIGH-1 regression: `with_gpu_lock.sh` does NOT create `$L/pid`; dead `:PGID` in `owner` must return (None, None) (never deadlock!)
    (holder_dir / "pid").unlink()
    (holder_dir / "owner").write_text("train:mlxtrainer-m5-stagenext-val-m4-20:0:99999999 2026-12-23 08:15:00\n")
    assert coop.current_gpu_lock_holder(lock_d) == (None, None)
    (holder_dir / "owner").write_text(f"train:mlxtrainer-m5-stagenext-val-m4-20:0:{my_pid} 2026-12-23 08:15:00\n")
    assert coop.current_gpu_lock_holder(lock_d) == (f"train:mlxtrainer-m5-stagenext-val-m4-20:0:{my_pid}", my_pid)

    # LOW-1 regression: empty GPU_LOCK_DIR="" falls back to DEFAULT_GPU_LOCK_DIR, and `eigen_swa_ab` (underscores) is ignored
    old_gl = os.environ.get("GPU_LOCK_DIR")
    os.environ["GPU_LOCK_DIR"] = ""
    try:
        assert coop.resolve_gpu_lock_dir() == coop.DEFAULT_GPU_LOCK_DIR
    finally:
        if old_gl is None:
            os.environ.pop("GPU_LOCK_DIR", None)
        else:
            os.environ["GPU_LOCK_DIR"] = old_gl
    (queue_d / "5").unlink()
    (queue_d / "6").symlink_to(f"{my_pid} train:mlxtrainer-eigen_swa_ab:0:{my_pid}")
    assert coop.detect_pending_gpu_lock_waiters(queue_d) == []


def test_blocker1_and_high2_high3_b20_writer_prep_and_entry_indexer(tmp_path: Path):
    prod_coop = _load_script_module("produce_b20_stq270_cooperative", "scripts/produce_b20_stq270_cooperative.py")

    # BLOCKER-1 + HIGH-3: fresh unbound dir removes stray `.metadata_never_index` and keeps `start_floor_gb=35.0`;
    # resumed bound dir (`binding.json` exists) lowers effective `start_floor_gb` to `stop_floor_gb + 1.0 = 19.0`.
    out_d = tmp_path / "entries_stage4_balanced"
    out_d.mkdir()
    (out_d / ".metadata_never_index").touch()
    eff_fresh = prod_coop.prepare_out_dir_for_mlx_prefix_writer(out_d, start_floor_gb=35.0, stop_floor_gb=18.0)
    assert eff_fresh == 35.0
    assert not (out_d / ".metadata_never_index").exists()

    (out_d / "binding.json").write_text('{"format":"exl3-frozen-prefix-disk-v1"}')
    eff_resume = prod_coop.prepare_out_dir_for_mlx_prefix_writer(out_d, start_floor_gb=35.0, stop_floor_gb=18.0)
    assert eff_resume == 19.0

    # HIGH-2: `index_valid_b20_entries` deduplicates overlapping historical dirs (first root wins),
    # skips boundary != 20, skips missing `state.safetensors`, and skips `.~tmp~` / `.pending-*`.
    r_s4 = tmp_path / "r_s4"
    r_old = tmp_path / "r_old"
    for root_p, bnd, has_state, dname, tok_hx in (
        (r_s4, 20, True, "ent_dup", "deadbeef01"),
        (r_old, 20, True, "ent_dup", "deadbeef01"),
        (r_old, 36, True, "ent_b36", "bad36"),
        (r_old, 20, False, "ent_nostate", "nostate"),
        (r_old, 20, True, ".pending-abc", "pend"),
    ):
        ed = root_p / dname
        ed.mkdir(parents=True, exist_ok=True)
        (ed / "entry.json").write_text(
            json.dumps({"format": "exl3-frozen-prefix-disk-v1", "boundary": bnd, "key": {"tokens_hex": tok_hx}})
        )
        if has_state:
            (ed / "state.safetensors").write_bytes(b"st")

    idx = ds_runner.index_valid_b20_entries([r_s4, r_old])
    assert idx == {"deadbeef01": str((r_s4 / "ent_dup").resolve())}


def test_verify_untainted_stage1_step48_warmstart_and_checkpoint_discovery(tmp_path: Path):
    # 1. Stage-3 path must fail closed immediately
    bad_s3 = tmp_path / "stage3_step-000072"
    bad_s3.mkdir()
    with pytest.raises(RuntimeError, match="Never warm-start"):
        ds_runner.verify_untainted_stage1_step48_warmstart(bad_s3)

    # 2. Valid Stage-1 step-000048 Sushi export must pass SHA-256 + step==48 check
    good_s1 = tmp_path / "step-000048"
    for part in ("core", "coda"):
        pd = good_s1 / part
        pd.mkdir(parents=True)
        (pd / "adapter.safetensors").write_bytes(f"dummy-{part}".encode("utf-8"))
        sha = hashlib.sha256((pd / "adapter.safetensors").read_bytes()).hexdigest()
        (pd / "adapter_config.json").write_text(json.dumps({"adapter_sha256": sha}) + "\n")
    (good_s1 / "loop.json").write_text(
        json.dumps({
            "format": "sushi-dsv41-loop-v1",
            "adapters": {
                "core": {"adapter_sha256": json.loads((good_s1 / "core/adapter_config.json").read_text())["adapter_sha256"]},
                "coda": {"adapter_sha256": json.loads((good_s1 / "coda/adapter_config.json").read_text())["adapter_sha256"]},
            },
            "source": {"source": "/Users/jasontitus/xray-1214-t1/winner/ckpt/step-000048/loop", "step": 48},
        }) + "\n"
    )
    info = ds_runner.verify_untainted_stage1_step48_warmstart(good_s1)
    assert info["step"] == 48 and info["kind"] == "sushi_export"

    # HIGH-5: mismatched coda layers `[36, 37, 38, 39]` vs Stage-4 `[36, 37]` must fail upfront during preflight!
    (good_s1 / "coda/adapter_config.json").write_text(
        json.dumps({
            "adapter_sha256": json.loads((good_s1 / "coda/adapter_config.json").read_text())["adapter_sha256"],
            "adapter_layers": [36, 37, 38, 39],
        }) + "\n"
    )
    with pytest.raises(ValueError, match="layers"):
        ds_runner.verify_untainted_stage1_step48_warmstart(good_s1)

    # Corrupting SHA-256 must fail closed
    (good_s1 / "coda/adapter_config.json").write_text(
        json.dumps({
            "adapter_sha256": hashlib.sha256((good_s1 / "coda/adapter.safetensors").read_bytes()).hexdigest(),
            "adapter_layers": [36, 37],
        }) + "\n"
    )
    (good_s1 / "coda/adapter.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ds_runner.verify_untainted_stage1_step48_warmstart(good_s1)

    # MEDIUM-2: `build_merged_holdout_bench_jsonl` skips JSON fences, omits shared `kbench` prompt-instruction
    # boilerplate (`__stmt`) whenever code fences exist (preventing 100% false-positive drops of Metal rows!), and normalizes base schema
    base_ho = tmp_path / "base_ho.jsonl"
    base_ho.write_text("".join(json.dumps({"task_id": f"ho_{i}", "code": f"void f_{i}() {{}}"}) + "\n" for i in range(108)))
    extra_ho = tmp_path / "val_m4_20.jsonl"
    extra_ho.write_text(
        json.dumps({
            "task_id": "m4_k1",
            "prompt_messages": [{"role": "user", "content": "Optimize this Metal kernel for an LLM inference engine.\n```metal\nkernel void m4_k1() {}\n```\n```json\n{\"secret_json_noise\": 123}\n```"}],
        }) + "\n"
    )
    merged_p, cnt = ds_runner.build_merged_holdout_bench_jsonl(
        base_holdout_bench_jsonl=base_ho,
        extra_holdout_jsonls=[extra_ho],
        out_bench_jsonl=tmp_path / "merged_ho.jsonl",
    )
    assert cnt == 109
    merged_rows = [json.loads(ln) for ln in merged_p.read_text().splitlines() if ln.strip()]
    assert not any(r["id"].endswith("__stmt") for r in merged_rows)
    code_row = next(r for r in merged_rows if r["id"] == "m4_k1")
    assert "kernel void m4_k1()" in code_row["text"]
    assert "secret_json_noise" not in code_row["text"]
    assert "Optimize this Metal kernel" not in code_row["text"]

    # 3. Checkpoint discovery ignores incomplete/tmp dirs and selects highest valid step
    ck_root = tmp_path / "ckpt"
    for st, complete in ((8, True), (16, True), (24, False)):
        d = ck_root / f"step-{st:06d}"
        (d / "loop").mkdir(parents=True)
        (d / "state.json").write_text("{}")
        if complete:
            (d / "optimizer.safetensors").write_bytes(b"ok")
            (d / "loop/loop_config.json").write_text("{}")
    (ck_root / ".step-000032.tmp.1234").mkdir()
    latest = ds_runner.find_latest_valid_checkpoint(ck_root)
    assert latest is not None and latest.name == "step-000016"


def test_cooperative_supervisor_yield_and_resume_loop(tmp_path: Path):
    import os

    m5_sup = _load_script_module("m5_stage4_cooperative_loop_sft_train", "scripts/m5_stage4_cooperative_loop_sft_train.py")
    # Create a tiny mock `with_gpu_lock.sh` + quantum script that yields (exit 75) on attempt 0 and succeeds (exit 0) on attempt 1
    fake_lock = tmp_path / "fake_with_gpu_lock.sh"
    fake_lock.write_text(
        "#!/bin/bash\n"
        "shift # job\n"
        "if [ \"${1:-}\" = \"--attempt\" ]; then att=\"$2\"; shift 2; fi\n"
        "[ \"${1:-}\" = \"--\" ] && shift\n"
        "FAKE_ATTEMPT=\"$att\" \"$@\"\n"
    )
    fake_lock.chmod(0o755)

    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        "import os, sys\n"
        "sys.exit(75 if os.environ.get('FAKE_ATTEMPT') == '0' else 0)\n"
    )
    # Redirect GPU_LOCK_DIR to isolated tmp_path so wait_until_external_gpu_scorers_finish returns immediately
    old_env = os.environ.get("GPU_LOCK_DIR")
    os.environ["GPU_LOCK_DIR"] = str(tmp_path / "isolated-gpu.lock.d")
    try:
        quanta = m5_sup.run_cooperative_gpu_phase(
            phase="train",
            with_gpu_lock_sh=fake_lock,
            lock_job="m5-ds1214-stage4",
            inner_cmd=[sys.executable, str(fake_worker)],
            status_path=tmp_path / "live_status.json",
        )
        assert quanta == 2
    finally:
        if old_env is None:
            os.environ.pop("GPU_LOCK_DIR", None)
        else:
            os.environ["GPU_LOCK_DIR"] = old_env


def test_pinned_qmm_safetensors_reload_zero_ulp_and_auto_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import types

    # 1. Always verify `resolve_pinned_qmm_layer_set`, header validation (`HIGH-2`), Sushi version ranking (`HIGH-1`),
    #    and `deployment.flags` exit-code check (`HIGH-3`) even inside headless/sandboxed sessions without Metal IOKit
    from layerstream import deployment

    bad_bin = tmp_path / "broken_sushi"
    bad_bin.write_text("#!/bin/sh\necho 'dyld missing' >&2\nexit 134\n")
    bad_bin.chmod(0o755)
    with pytest.raises(RuntimeError, match="failed with exit code 134"):
        deployment.flags(str(bad_bin))

    share_d = tmp_path / "sushi_share"
    for rel in (
        "v1.11.2/sushi",
        "v1.11.2.previous/sushi",
        "v1.11.3-head-28daacddf/sushi",
        "v2.0.0-preview1-28daacddf/bin/sushi",
    ):
        p = share_d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(0o755)
    monkeypatch.delenv("LAYERSTREAM_SUSHI_BIN", raising=False)
    picked = runner.resolve_local_sushi_binary(share_root_override=share_d)
    assert picked == (share_d / "v2.0.0-preview1-28daacddf/bin/sushi").resolve()

    layers_20 = list(range(20, 40))
    monkeypatch.setenv("EXL3_QMM_PIN_LAYERS", "auto")
    monkeypatch.setenv("EXL3_QMM_HEADROOM_GB", "29.5")

    trainer_src = Path("/Users/jasontitus/experiments/mlx-stq-trainer/src")
    if str(trainer_src) not in sys.path:
        sys.path.insert(0, str(trainer_src))

    try:
        import mlx.core as mx
    except ImportError:
        fake_qmm = types.ModuleType("exl3_mlx.qmm_moe")
        fake_qmm.QMM_MODES = {"h128_affine2_128": {"group_size": 128, "bits": 2, "mode": "affine"}}
        fake_qmm.QMM_HADAMARD_MODES = frozenset({"h128_affine2_128"})

        def _auto_budget(layers, core_layers, *, available_ram_gb, bank_gb, headroom_gb=22.0):
            usable = max(0.0, float(available_ram_gb) - float(headroom_gb))
            max_p = int(usable // float(bank_gb))
            cs = set(core_layers)
            ordered = sorted(layers, key=lambda lid: (0 if lid in cs else 1, lid))
            pinned = set(ordered[:max_p])
            return pinned, set(layers) - pinned

        fake_qmm.auto_budget_qmm_layers = _auto_budget
        fake_pkg = types.ModuleType("exl3_mlx")
        fake_pkg.qmm_moe = fake_qmm
        monkeypatch.setitem(sys.modules, "exl3_mlx", fake_pkg)
        monkeypatch.setitem(sys.modules, "exl3_mlx.qmm_moe", fake_qmm)

        # Verify pure-Python pre-`mx.load` truncated `.safetensors` rejection (`HIGH-2`)
        trunc_p = tmp_path / "trunc.safetensors"
        runner._write_safetensors_f32_pure_numpy(
            trunc_p,
            {k: np.zeros((4, 8), dtype=np.float32) for k in ("w1", "s1", "b1", "w3", "s3", "b3", "w2", "s2", "b2", "suh1", "svh1", "suh3", "svh3", "suh2", "svh2")},
        )
        ds_runner.validate_qmm_safetensors_header_before_load(trunc_p, mode_name="h128_affine2_128", expected_n_exp=4)
        with pytest.raises(ValueError, match="expert count"):
            ds_runner.validate_qmm_safetensors_header_before_load(trunc_p, mode_name="h128_affine2_128", expected_n_exp=256)
        trunc_p.write_bytes(trunc_p.read_bytes()[:-17])
        with pytest.raises(ValueError, match="size mismatch"):
            ds_runner.validate_qmm_safetensors_header_before_load(trunc_p, mode_name="h128_affine2_128")

        monkeypatch.setattr(ds_runner, "_metal_device_info", lambda: {"max_recommended_working_set_size": 115_448_725_504, "memory_size": 137_438_953_472})
        p_m5, s_m5, pol_m5 = ds_runner.resolve_pinned_qmm_layer_set(layers_20)
        assert len(p_m5) == 20 and len(s_m5) == 0, pol_m5
        monkeypatch.setattr(ds_runner, "_metal_device_info", lambda: {"max_recommended_working_set_size": 51_539_607_552, "memory_size": 68_719_476_736})
        p_m2, s_m2, _ = ds_runner.resolve_pinned_qmm_layer_set(layers_20)
        assert len(p_m2) == 5 and len(s_m2) == 15 and p_m2.issubset(set(range(24, 36)))
        return

    from exl3_mlx import qmm_moe

    qmm_moe.QMM_MODES.setdefault("h128_affine2_128", {"group_size": 128, "bits": 2, "mode": "affine"})
    rng = np.random.default_rng(1214)
    n_exp, d_in, d_ff = 4, 128, 128
    tris = []
    hads = []
    for _i_p, (out_d, in_d) in enumerate(((d_ff, d_in), (d_ff, d_in), (d_in, d_ff))):
        w_f = mx.array(rng.standard_normal((n_exp, out_d, in_d)).astype(np.float32) * 0.05)
        q = mx.quantize(w_f, group_size=128, bits=2, mode="affine")
        tris.append((q[0], q[1], q[2]))
        suh = mx.array((1.0 + 0.1 * rng.standard_normal((n_exp, in_d))).astype(np.float32))
        svh = mx.array((1.0 + 0.1 * rng.standard_normal((n_exp, out_d))).astype(np.float32))
        hads.append((suh, svh))

    orig_bank = qmm_moe.QMMExpertBank(
        tris[0], tris[1], tris[2], "h128_affine2_128",
        pin_gpu=True, token_chunk=64, had_scales=tuple(hads),
    )
    st_p = tmp_path / "layer_20_h128_affine2_128.safetensors"
    qmm_moe.DiskStreamedQMMBank.from_bank(orig_bank, st_p)
    reloaded_bank = ds_runner.load_pinned_qmm_bank_from_safetensors(
        st_p, mode_name="h128_affine2_128", token_chunk=64, expected_n_exp=n_exp
    )

    assert reloaded_bank.pin_gpu is True
    assert reloaded_bank.nbytes() == orig_bank.nbytes()

    # Verify truncated shard rejection BEFORE mx.load (`HIGH-2`)
    bad_st_p = tmp_path / "truncated_layer_20.safetensors"
    bad_st_p.write_bytes(st_p.read_bytes()[:-31])
    with pytest.raises(ValueError, match="size mismatch"):
        ds_runner.load_pinned_qmm_bank_from_safetensors(bad_st_p, mode_name="h128_affine2_128", token_chunk=64)

    x = mx.array(rng.standard_normal((12, d_in)).astype(np.float32)).astype(mx.bfloat16)
    idx = mx.array(rng.integers(0, n_exp, size=(12, 2), dtype=np.int32))
    w = mx.array(np.abs(rng.standard_normal((12, 2)).astype(np.float32)))
    cot = mx.array(rng.standard_normal((12, d_in)).astype(np.float32)).astype(mx.bfloat16)

    y_orig = np.array(orig_bank.forward([x], [idx], [w], limit=7.0)[0].astype(mx.float32))
    y_rel = np.array(reloaded_bank.forward([x], [idx], [w], limit=7.0)[0].astype(mx.float32))
    assert np.array_equal(y_orig, y_rel), f"max diff={np.max(np.abs(y_orig - y_rel))}"

    dx_o, dw_o = orig_bank.backward([x], [idx], [w], [cot], limit=7.0)
    dx_r, dw_r = reloaded_bank.backward([x], [idx], [w], [cot], limit=7.0)
    assert np.array_equal(np.array(dx_o[0]), np.array(dx_r[0]))
    assert np.array_equal(np.array(dw_o[0]), np.array(dw_r[0]))

    monkeypatch.setattr(ds_runner, "_metal_device_info", lambda: {"max_recommended_working_set_size": 115_448_725_504, "memory_size": 137_438_953_472})
    p_m5, s_m5, pol_m5 = ds_runner.resolve_pinned_qmm_layer_set(layers_20)
    assert len(p_m5) == 20 and len(s_m5) == 0, pol_m5

    monkeypatch.setattr(ds_runner, "_metal_device_info", lambda: {"max_recommended_working_set_size": 51_539_607_552, "memory_size": 68_719_476_736})
    p_m2, s_m2, _ = ds_runner.resolve_pinned_qmm_layer_set(layers_20)
    assert len(p_m2) == 5 and len(s_m2) == 15 and p_m2.issubset(set(range(24, 36)))





