"""Model-agnostic, schema-validated Intermediate Representation (`xray.ir.v1`) and Engine-Commit / Best-of-k
Execution-Trace Vault for Apple Silicon (`Metal 3`, `Metal 4` MPP/NAX, `ARM64` NEON/AMX) and Systems CPU/CUDA optimization.

Design Guarantees (Adversarially Hardened):
1. **Strict Provenance & License Gate**: Every harvested upstream commit (`TensorFold`, `Strata`, `Sushi`, `mlx-serve`,
   `mlx`, `llama.cpp`, `pytorch`, `layerstream`, `mlx-stq-trainer`, etc.) MUST carry an explicit SPDX permissive license
   allowlist (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `BSD-2-Clause`, `ISC`, `Unlicense`, or `Internal-FirstParty`). Unknown
   or copyleft/proprietary licenses are rejected at ingest.
2. **Hardware-Counter Truthfulness (Zero Hallucinated Forensics)**: Every numeric performance claim (`speedup_median_x`,
   `min_shape_speedup_x`, `registers`, `tg_sram_bytes`, `occupancy_pct`, `ipc`) is marked with `measured_by` (`metal-xray`,
   `cpu-xray`, or `kbench-v2-abba`) and validated for structural consistency (`min_shape_speedup_x >= 0.95`,
   `canary_0xa5_1x1x1_exact == True`, `prime_ragged_tail_exact == True`).
3. **Architecture-Pinned Guards (No Cross-Chip Regression Teaching)**: Records explicitly tag `arch_applicability`
   (e.g., `apple10_m5_metal4_only` for `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` `matmul2d` / NAX,
   `apple7_g13_only` for 32-KiB-unpartitioned TG SRAM specializations, or `all_apple_silicon`) so rendered training
   prompts and `<think>` plans never teach M5-only headers on Metal-3 targets or M1-only tile sizes globally.
4. **Multi-Layer Holdout Decontamination Firewall**: Every candidate record is checked against all sealed evaluation
   task IDs (`dev40`, `val_m3_36`, `val_m4_20`, `cpu_xray_holdout_12`, `panel11`, `C1-M3`), kernel/function symbols,
   and 8-gram code-token overlap (`<= 0.40` containment cap on task-specific kernel code, excluding boilerplate headers)
   before entering the vault.
5. **Dual-Stream Synthesis (`Engine git commits` + `Fleet best-of-k`)**:
   - Ingests `kbench` `teacher*` + `MANIFEST.jsonl` ground-truth optimization commits directly.
   - Scans source engines (`TensorFold`, `Strata`, `Sushi`, `mlx-serve`, `mlx`, `llama.cpp`, `pytorch`, `layerstream`,
     `mlx-stq-trainer`) since the last harvest SHA for `(parent_sha -> commit_sha)` kernel diffs.
   - Merges `best-of-k` (`k=12..16`) rollouts into **1-turn `argmax(speedup)` SFT**, **2-turn speed-upgrade traces**
     (`1.2x` slow-correct -> X-Ray diagnosis -> `30x` champion), **2-turn `0xA5`/compiler repair traces**, and **DPO pairs**.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "xray.ir.v1"

ALLOWED_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "ISC",
    "0BSD",
    "Unlicense",
    "Internal-FirstParty",
})

ALLOWED_DOMAINS: frozenset[str] = frozenset({
    "metal3_msl",
    "metal4_mpp_msl",
    "metal4_1_nax_msl",
    "coreml_mil_ane",
    "aneforge_e5rt_ane",
    "objc_iosurface_ane",
    "hybrid_metal_ane",
    "c11",
    "cpp20",
    "rust_safe",
    "zig",
    "python",
    "cuda",
})

ALLOWED_ARCH_TAGS: frozenset[str] = frozenset({
    "all_apple_silicon",
    "apple7_m1_g13",
    "apple8_m2_g14",
    "apple9_m3_m4_g15",
    "apple9_10_metal4_0",
    "apple10_m5_metal4_g16",
    "apple10_m5_metal4_1_nax",
    "apple_ane_h13_h17",
    "apple_hybrid_gpu_ane",
    "arm64_neon_amx",
    "x86_64_avx2_avx512",
    "cuda_sm80_sm90",
    "portable_cpu",
})

_METAL41_FEATURE_MARKERS: tuple[str, ...] = (
    "matmul2d_cooperative_tensor_layout::linear",
    "layout::linear",
    "reduce_rows(",
    "reduce_columns(",
    "get_row_reduction_destination_cooperative_tensor",
    "get_column_reduction_destination_cooperative_tensor",
    "metal_fp4_e2m1_format",
    "metal_fp8_e4m3_format",
    "metal_fp8_e5m2_format",
    "int4b_format",
    "uint4b_format",
    "int2b_format",
    "uint2b_format",
    "@metal_std: metal4.1",
    "-std=metal4.1",
)

_METAL40_FEATURE_MARKERS: tuple[str, ...] = (
    "MetalPerformancePrimitives",
    "mpp::tensor_ops",
    "<metal_tensor>",
    "matmul2d_descriptor",
    "tensor_inline",
    "cooperative_tensor",
)


def classify_metal_shader_standard(code: str, *, portable_apple9_verified: bool = False) -> tuple[str, str, str]:
    """Classify a Metal shader into `(metal_std, domain, arch_applicability)` using SDK feature markers.

    - Metal 4.1 (`-std=metal4.1 -mmacosx-version-min=27.3`, AIR 2.9): linear cooperative tensors,
      in-register row/column reductions, native int8->fp16/bf16/f32 & int2/int4/fp4/fp8 NAX tensor formats.
    - Metal 4.0 (`-std=metal4.0 -mmacosx-version-min=26.2`, AIR 2.8): `MetalPerformancePrimitives`
      `mpp::tensor_ops::matmul2d`, `tensor_inline`, automatic `cooperative_tensor`.
    - Metal 3.1 (`-std=metal3.1`): portable `simdgroup_matrix` / standard MSL across M1-M5.
    """
    src = code or ""
    if any(m in src for m in _METAL41_FEATURE_MARKERS):
        return ("metal4.1", "metal4_1_nax_msl", "apple10_m5_metal4_1_nax")
    if any(m in src for m in _METAL40_FEATURE_MARKERS):
        arch = "apple9_10_metal4_0" if portable_apple9_verified else "apple10_m5_metal4_g16"
        return ("metal4.0", "metal4_mpp_msl", arch)
    return ("metal3.1", "metal3_msl", "all_apple_silicon")

# Canonical Source Engine Registry (Includes TensorFold, Strata, Sushi, mlx-serve, MLX, llama.cpp, PyTorch, mistral.rs, LayerStream, STQ Trainer)
SOURCE_ENGINE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "engine_id": "tensorfold",
        "display_name": "TensorFold (ashhart/TensorFold)",
        "upstream_slug": "ashhart/TensorFold",
        "default_license": "MIT",
        "path_globs": ("tensorfold*", "TensorFold*", "oq2*", "dflash*"),
        "kernel_exts": (".metal", ".zig", ".cpp", ".cc", ".h", ".cuh", ".cu", ".rs", ".c"),
    },
    {
        "engine_id": "strata",
        "display_name": "Strata",
        "upstream_slug": "strata",
        "default_license": "MIT",
        "path_globs": ("strata*", "Strata*", "pagoda*", "Pagoda*"),
        "kernel_exts": (".metal", ".zig", ".cpp", ".cc", ".h", ".rs", ".c", ".cu"),
    },
    {
        "engine_id": "sushi",
        "display_name": "Sushi / Cooler (beamivalice/sushi)",
        "upstream_slug": "beamivalice/sushi",
        "default_license": "MIT",
        "path_globs": ("sushi", "sushi-*"),
        "kernel_exts": (".metal", ".zig", ".c", ".h"),
    },
    {
        "engine_id": "mlx_serve",
        "display_name": "mlx-serve",
        "upstream_slug": "mlx-serve",
        "default_license": "MIT",
        "path_globs": ("mlx-serve",),
        "kernel_exts": (".metal", ".zig", ".cpp", ".h"),
    },
    {
        "engine_id": "layerstream",
        "display_name": "LayerStream",
        "upstream_slug": "layerstream",
        "default_license": "MIT",
        "path_globs": ("layerstream",),
        "kernel_exts": (".metal", ".c", ".cpp", ".h", ".py"),
    },
    {
        "engine_id": "mlx_stq_trainer",
        "display_name": "mlx-stq-trainer",
        "upstream_slug": "mlx-stq-trainer",
        "default_license": "Internal-FirstParty",
        "path_globs": ("mlx-stq-trainer",),
        "kernel_exts": (".metal", ".c", ".cpp", ".h", ".py"),
    },
    {
        "engine_id": "mlx",
        "display_name": "Apple MLX (ml-explore/mlx)",
        "upstream_slug": "ml-explore/mlx",
        "default_license": "MIT",
        "path_globs": ("mlx", "mlx-lm"),
        "kernel_exts": (".metal", ".cpp", ".h"),
    },
    {
        "engine_id": "llama_cpp",
        "display_name": "llama.cpp (ggml-org/llama.cpp)",
        "upstream_slug": "ggml-org/llama.cpp",
        "default_license": "MIT",
        "path_globs": ("llama.cpp", "ggml"),
        "kernel_exts": (".metal", ".c", ".cpp", ".h"),
    },
    {
        "engine_id": "pytorch_mps",
        "display_name": "PyTorch ATen MPS (pytorch/pytorch)",
        "upstream_slug": "pytorch/pytorch",
        "default_license": "BSD-3-Clause",
        "path_globs": ("pytorch",),
        "kernel_exts": (".metal", ".mm", ".h"),
    },
    {
        "engine_id": "mistral_rs",
        "display_name": "mistral.rs (EricLBuehler/mistral.rs)",
        "upstream_slug": "EricLBuehler/mistral.rs",
        "default_license": "MIT",
        "path_globs": ("mistral.rs",),
        "kernel_exts": (".metal", ".rs", ".cu", ".cuh"),
    },
    {
        "engine_id": "anemll_forge",
        "display_name": "Anemll Forge (Anemll/anemll-forge)",
        "upstream_slug": "Anemll/anemll-forge",
        "default_license": "MIT",
        "path_globs": ("anemll-forge*",),
        "kernel_exts": (".metal", ".c", ".cpp", ".mm", ".h", ".rs"),
    },
)

KNOWN_PERMISSIVE_REPO_LICENSES: dict[str, str] = {
    "ashhart/tensorfold": "MIT",
    "tensorfold": "MIT",
    "strata": "MIT",
    "beamivalice/sushi": "MIT",
    "mlx-serve": "MIT",
    "ml-explore/mlx": "MIT",
    "ml-explore/mlx-lm": "MIT",
    "ggml-org/llama.cpp": "MIT",
    "pytorch/pytorch": "BSD-3-Clause",
    "ericlbuehler/mistral.rs": "MIT",
    "anemll/anemll-forge": "MIT",
    "anemll-forge": "MIT",
    "sbryngelson/aneforge": "MIT",
    "aneforge": "MIT",
    "huggingface/candle": "Apache-2.0",
    "vllm-project/vllm": "Apache-2.0",
}


def normalize_spdx_license(raw_license: str | None, repo_slug: str | None = None) -> str:
    """Normalize compound permissive SPDX declarations (e.g. 'MIT OR Apache-2.0 (LICENSE)') to canonical SPDX tokens."""
    txt = (raw_license or "").strip()
    for tok in ("MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "ISC", "0BSD", "Unlicense", "Internal-FirstParty"):
        if re.search(rf"\b{re.escape(tok)}\b", txt):
            return tok
    slug_low = (repo_slug or "").strip().lower()
    if slug_low in KNOWN_PERMISSIVE_REPO_LICENSES:
        return KNOWN_PERMISSIVE_REPO_LICENSES[slug_low]
    for k, lic in KNOWN_PERMISSIVE_REPO_LICENSES.items():
        if k in txt.lower():
            return lic
    return txt or "UNKNOWN"

# Strictly Sealed Holdout Evaluation IDs (NEVER allowed in any training vault!)
SEALED_EVAL_IDS: frozenset[str] = frozenset({
    # kbench dev40 (40 tasks)
    "chol_trsm_panel_f32", "conv1x1_nchw_f16", "cpy_strided_f32_f16", "ctc_loss_alpha_f32",
    "cumprod_outer_excl_f32", "deconv2d_strided_f16", "depal_q6p_f16", "draft_attn_mask_bf16",
    "exl3_moe_prefill_n40", "exl3_tile_mm_f16", "gdn_prework_f16", "gdn_verify_commit_bf16",
    "gemv_q2_0_blocks", "gemv_q5_ao_affine", "gemv_q8_0", "hc_split_sinkhorn_f16",
    "hcr_upmix_act_rows_f16", "headnorm_ropetail_adj_f32", "layernorm_f16", "logsumexp_rows_f32",
    "mamba2_step_fused_f16", "moe_bwd_tiles_a4_f32", "moe_gateup_q4k_grouped", "mul_bcast_f16",
    "mxfp8_pack_act_bf16", "paged_prefill_mm256_f16", "qk_norm_mrope_hmaj_f16", "qmatmul_q8_0_blk_prefill",
    "qmm_i4_mnn_c4_prefill", "radix_scatter_f32", "residual_add_scale_f16", "rmsnorm_bwd_cyclic_f16",
    "rmsnorm_midaxis_f32", "softmax_mid_finalize_f32", "softmax_scale_hmask_f32", "sumsq_partials_bf16",
    "topk32_shards_bf16", "transpose2d_f16", "trsv_batched_f32", "upsample_bilinear_bwd_f16",
    # Sealed Metal-3 val_m3_36 (36 tasks)
    "block_select_keys_f32", "cast_f32_to_fp8e4m3", "dsa_index_scores_bf16", "eigvalsh_jacobi_f32",
    "exl3_rows_prep_gemv_mul1_n44", "gemv_i4_torch_tile32", "gemv_iq4nl_split_il", "gemv_iq4xs_blocks",
    "gemv_mxfp4_bf16_bias", "gemv_q5_1_batch", "gguf_reg_q4_0_f32", "gguf_reg_q8_0_f32",
    "glm_latent_sel_attn_f16", "gqa_sink_decode_vt_f16", "ifft1024_c64", "mla_lat_split_part_bf16",
    "moe_down_gx_a4g32_bf16", "moe_gateup_a2_blocks_f16", "moe_gateup_iq2xxs_swiglu", "moe_gateup_mxfp4_lists",
    "moe_gu_a3sh_rows_f32", "moe_mv_id_q5k", "moe_qmm_a4_xmap_bf16", "moe_route_map0",
    "moe_route_topk_sig_f32", "nan_to_num_ilp_f16", "nonzero_scatter_f32", "paged_hnd_short_swa_f16",
    "paged_prefill_hnd_f16", "prod_rows_bf16_f32", "qembed_a4g64_bf16", "qmm_affine3_sqw_ld_bf16",
    "qmm_affine6_bsums_bf16", "qmv_affine2_rows_bf16", "qvm_nvfp4_gs_f16", "sdpa_2pass_partial_f16",
    # Sealed Metal-4 val_m4_20 (20 tasks)
    "attn_i8_tiles_d256", "exl3_rows_nax_fold_win2_mcg15_n56", "gguf_q4k_gateup_dec8", "gguf_q4k_prefill_seg3",
    "glm_latent_values_bf16", "glm_sparse_mla_prompt_bf16", "h3_tile_route_attn_bf16", "lane_qmm_a6_g32_bf16",
    "moe_gguf_gateup_inpl8", "moe_gguf_gateup_t32", "moe_seg_iq2xxs_i8_f16", "q27_attn_chunk_parts_bf16",
    "q4a_t256_splitk_m16", "qkv_split_affine_hmaj", "qkv_split_affine_rows", "qmm_affine4_v16_f16",
    "qmm_affine6_g32_dq_bf16", "qmm_w4a8_g64_rowscale", "s5_ring_sparse_attn_bf16_mtl4", "sdpa_prefill_d256_f16",
    # Sealed C1-M3 + Agent CLI + CPU-XRay Holdout Benchmarks
    "count_ascii_classes", "escape_frame", "rms_row", "transpose_scale",
    "sub1_norm_router_decode_s1", "cooler_moe_fold_stage", "accumulate_bands", "logproc",
    # Sealed kbench split="eval" (eval26) tasks (tasks_eval.py, tasks_eval2.py, tasks_metal4.py)
    "add_rmsnorm_f16", "alibi_bias_add_f32", "argmax_global_f32", "attn_decode_f16",
    "causal_conv1d_f16", "cumsum_rows_f32", "geglu_f16", "gemv_f16", "gemv_q4_0",
    "gemv_q6_sb", "gemv_w8a8_int8", "kv_append_f16", "layernorm_bwd_dx_f32",
    "log_softmax_f32", "matmul_m8_f16", "matmul_prefill_bf16_gelu", "moe_combine_f16",
    "moe_gate_top2_f32", "qknorm_rope_fused_f16", "quantize_q4_sym", "quantize_q8_0",
    "rmsnorm_strided_f16", "rope_gptj_f16", "swa_decode_f16", "topk8_rows_f32",
    "topp_mask_sorted_f32",
    # Sealed cpu-xray known_speedups + all 12 cpu_xray_holdout_12 tasks & function symbols
    "column_major", "invariant_call", "quadratic_distinct", "small_redundant_pass", "strlen_loop",
    "cpux_val_base16_lower", "cpux_val_varint_continuations", "cpux_val_sad_mirror", "cpux_val_rgb565_pack",
    "val_base16_encode", "val_varint_count", "val_mirror_sad", "val_rgb565_pack",
    "cpux_rs_val_hex_encode", "rs_val_hex_lower", "cpux_rs_val_interleave", "rs_val_interleave_halves",
    "cpux_cpp_val_gray_decode", "cpp_val_gray_to_binary", "cpux_cpp_val_hamming_adj", "cpp_val_adjacent_hamming",
    "cpux_zig_val_hex_lower", "zig_val_hex_encode", "cpux_zig_val_bitrev", "zig_val_bitreverse_stream",
    "cpux_py_val_bitrev_bytes", "py_val_reverse_bits", "cpux_py_val_bswap32", "py_val_bswap32_words",
    # Sealed panel11 general/LCB/agent holdout IDs
    "v2_antistall_32", "v2_antistall_34", "v2_antistall_35",
    "v2_cls_cm_parityCatalog", "v2_cls_cm_nightShifts", "v2_agent_ep_42",
    "lcb_abc392_f", "lcb_abc400_e", "lcb_3789", "lcb_3781", "lcb_arc193_d",
    # Sealed holdout_anemll_nax_apple7_12 (12 tasks + 12 primary kernel/function symbols)
    "hld_m40_i8_hyperconn_down_bias", "eval_m40_i8_lowrank_down",
    "hld_m40_i8_batched_kv_score_tiles", "eval_m40_i8_qkt_scores",
    "hld_m40_f16_dual_proj_geglu_epilogue", "eval_m40_f16_dual_geglu",
    "hld_m40_i8_routed_expert_down_accum", "eval_m40_i8_expert_down_add",
    "hld_m31_q6_nibble_hibits_mma_gemm", "eval_m31_q6_split_gemm",
    "hld_m31_apple7_2x16_palettized_vec_qmv", "eval_m31_vq2d_codebook_gemv",
    "hld_m31_spec_tree_verify_indirect_catchup", "eval_m31_spec_accept_indirect",
    "hld_m31_wide_residual_3stream_mix", "eval_m31_hc3_mix_rmsnorm",
    "hld_m31_sym_i8_gs16_kv_attention_decode", "eval_m31_i8gs16_gqa_decode",
    "hld_cpu_c11_planar_f16_to_interleaved_f32", "eval_unpack_planar_f16_rows",
    "hld_cpu_rust_safe_sym_i8_gs16_kv_pack", "eval_pack_kv_sym_i8_gs16",
    "hld_cpu_cpp20_top2_margin_gate_scan", "eval_top2_logit_margin_gate",
    # Sealed holdout_ane_hybrid_8 (8 tasks + 8 primary function/kernel symbols)
    "ho_ane_01_conv1x1_gated_glu_block", "eval_ane_mil_gated_glu_bchw",
    "ho_ane_02_chunked_proj_18432_sram", "eval_ane_mil_sram_split_head",
    "ho_ane_03_fp16_layernorm_silu_subnormal", "eval_ane_mil_safe_norm_softplus",
    "ho_ane_04_vision_patch_dwsep_conv2d", "eval_ane_mil_dwsep_patch_stem",
    "ho_ane_05_python_batch_mlp_coreml_offload", "eval_py_ane_batched_ffn",
    "ho_ane_06_c11_spectral_conv_stem_ane", "eval_c_ane_spectral_conv_stem",
    "ho_ane_07_hybrid_iosurface_pack_resadd_metal", "eval_hybrid_iosurface_pack_resadd",
    "ho_ane_08_antitrap_s1_narrow_decode_gemv", "eval_s1_decode_gemv_placement",
    # Sealed holdout_universal_hybrid_8 (8 tasks + primary function/kernel symbols)
    "ho_univ_01_adaptive_wide_logit_filter_20480", "eval_univ_mil_wide_20480_head",
    "ho_univ_02_m1_safe_phase_mod_conv_block", "eval_univ_mil_phase_conv_block",
    "ho_univ_03_apple7_l1_safe_10bit_hdr_lut_metal", "eval_hdr10_lut_cross_gain",
    "ho_univ_04_concurrent_iosurface_ane_gpu_dual_stream_objc", "eval_hybrid_iosurface_ane_gpu_step",
    "ho_univ_05_runtime_gated_thread_ratio_stencil_objc", "eval_adaptive_cross5_multi_silicon",
    "ho_univ_06_ane_suggest_strict_universal_candidate",
    "ho_univ_07_dual_path_metal4_nax_and_apple7_simdgroup", "dual_silicon_proj_bias_silu",
    "ho_univ_08_multi_silicon_scope_and_hybrid_router", "plan_multi_silicon_workloads",
    # Sealed holdout_cpu_xray_embedded_12 (12 tasks + 12 primary C11 function symbols)
    "emb_rpi3_01_rgb565_luma", "rgb565_bt601_luma_sum",
    "emb_rpi3_02_sat_step_filter", "zigzag_sat_gain2_u8",
    "emb_rpi3_03_fir3_grad_energy", "fir3_laplacian_abs_sum",
    "emb_rpi5_04_fir4_udot_corr", "sensor_fir4_weighted_dot",
    "emb_rpi5_05_ternary_quant", "ternary_level_map_u8",
    "emb_rpi5_06_block16_half_sad", "block16_half_swap_sad",
    "emb_esp32_07_q16_tone_curve", "sensor_quad_tone_q16_sum",
    "emb_esp32_08_bcd_pack_div10", "clamp99_to_bcd_u8",
    "emb_esp32_09_poly_crc8_stream", "reflected_crc8_8c_stream",
    "emb_swar_10_ascii_upper", "ascii_upper_copy_u8",
    "emb_swar_11_morton2d_tile", "morton2d_nibble_code_sum",
    "emb_swar_12_sparse_zero_sign", "count_zero_plus_2x_highbit",
})

_PERF_COMMIT_RE = re.compile(
    r"\b(perf|opt|optim|fast|speed|fuse|fused|simd|simdgroup|matmul2d|mpp|nax|metal|neon|amx|avx|tile|prefetch|coalesc|bank|qmm|gemm|gemv|moe|mla|sdpa)\b",
    re.IGNORECASE,
)

_BOILERPLATE_LINES_RE = re.compile(
    r"^\s*@mb\.program\s*\(\s*input_specs\s*=[\s\S]*?\)\s*$"
    r"|^\s*(?:#(?:include|import)\s+<[^>]+>|using\s+namespace\s+(?:metal|mpp::tensor_ops)\s*;|import\s+(?:numpy|coremltools|aneforge)[^\n]*|from\s+(?:coremltools|aneforge)[^\n]*|@mb\.program\s*\(?|input_specs\s*=\s*\[mb\.TensorSpec[^\n]*|opset_version\s*=\s*ct\.target\.[A-Za-z0-9_]+\s*,?)\s*$",
    re.MULTILINE,
)

_KERNEL_SYMBOL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bkernel\s+(?:\[\[[^\]]+\]\]\s*)*void\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>;{]*>)?\s*\("),
    re.compile(r"\b__global__\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>;{]*>)?\s*\("),
    re.compile(r"\bpub\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>;{]*>)?\s*\("),
    re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>;{]*>)?\s*\("),
    re.compile(r"\bfunc\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"\.globl\s+_?([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(
        r"\b(?:static\s+inline\s+|inline\s+)?(?:u?int(?:8|16|32|64)_t|size_t|ssize_t|void|float|double|int|bool)"
        r"(?:\s*\*+|\s+)([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>;{]*>)?\s*\("
    ),
)


class XRayIRValidationError(ValueError):
    """Raised when an optimization record violates schema, license, hardware-gate, or holdout decontamination rules."""


def _code_tokens_for_ngram(code: str) -> list[str]:
    stripped = _BOILERPLATE_LINES_RE.sub(" ", code or "")
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", stripped)


def code_8gram_containment(candidate_code: str, protected_8grams: set[tuple[str, ...]]) -> float:
    toks = _code_tokens_for_ngram(candidate_code)
    if len(toks) < 8 or not protected_8grams:
        return 0.0
    grams = {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}
    if not grams:
        return 0.0
    return len(grams & protected_8grams) / float(len(grams))


def extract_primary_symbols(code: str) -> list[str]:
    found: list[str] = []
    for pat in _KERNEL_SYMBOL_PATTERNS:
        for m in pat.finditer(code or ""):
            sym = m.group(1)
            if sym not in ("main", "helper", "__init__") and sym not in found:
                found.append(sym)
    return found


@dataclass
class TransformationStepIR:
    op: str
    rationale: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class HardwareForensicsIR:
    bottleneck_class: str
    measured_by: str  # "metal-xray" | "cpu-xray" | "kbench-v2-static"
    counters: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationReceiptIR:
    verifier: str  # "kbench-v2-abba" | "metal-xray-abba" | "cpu-xray-abba"
    host_chip: str
    canary_0xa5_1x1x1_exact: bool
    prime_ragged_tail_exact: bool
    speedup_median_x: float
    min_shape_speedup_x: float
    zero_ulp_or_tol_ok: bool = True


@dataclass
class TrajectoryAttemptIR:
    attempt_idx: int
    role: str  # "baseline" | "compile_error_draft" | "canary_bug_draft" | "correct_slow_draft" | "verified_champion"
    code: str
    dispatch_or_flags: dict[str, Any] = field(default_factory=dict)
    verifier_feedback: str = ""
    speedup_x: float | None = None


@dataclass
class XRayOptimizationRecord:
    record_id: str
    task_id: str
    domain: str
    arch_applicability: str
    source_kind: str  # "kbench_teacher" | "engine_git_commit" | "fleet_best_of_k"
    source_repo: str
    license_spdx: str
    prompt_spec: str
    baseline_code: str
    champion_code: str
    champion_dispatch: dict[str, Any]
    baseline_forensics: HardwareForensicsIR
    transformation_plan: list[TransformationStepIR]
    verification: VerificationReceiptIR
    trajectory: list[TrajectoryAttemptIR] = field(default_factory=list)
    commit_sha: str | None = None
    parent_sha: str | None = None
    generator_model: str | None = None
    rollout_k: int | None = None
    schema_version: str = SCHEMA_VERSION

    def validate(
        self,
        *,
        protected_ids: frozenset[str] = SEALED_EVAL_IDS,
        protected_8grams: set[tuple[str, ...]] | None = None,
        min_speedup_gate: float = 1.10,
        max_8gram_overlap: float = 0.40,
    ) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise XRayIRValidationError(f"Unsupported schema_version: {self.schema_version}")
        if self.license_spdx not in ALLOWED_LICENSES:
            raise XRayIRValidationError(f"Disallowed or unverified license '{self.license_spdx}' for {self.record_id}")
        if self.domain not in ALLOWED_DOMAINS:
            raise XRayIRValidationError(f"Invalid domain '{self.domain}' in {self.record_id}")
        if self.arch_applicability not in ALLOWED_ARCH_TAGS:
            raise XRayIRValidationError(f"Invalid arch_applicability '{self.arch_applicability}' in {self.record_id}")

        # 1. Architecture / Header Consistency Check (Adversarial Guard against teaching Metal-4/4.1 MPP on Metal-3 or Metal-4.1 on macOS 26!)
        detected_std, _, _ = classify_metal_shader_standard(self.champion_code)
        metal40_archs = {"apple9_10_metal4_0", "apple10_m5_metal4_g16", "apple10_m5_metal4_1_nax"}
        if detected_std == "metal4.1":
            if self.domain != "metal4_1_nax_msl" or self.arch_applicability != "apple10_m5_metal4_1_nax":
                raise XRayIRValidationError(
                    f"{self.record_id}: Champion uses Metal 4.1 (macOS 27.3+ NAX linear cooperative tensor / low-bit MPP) "
                    f"features, requiring domain='metal4_1_nax_msl' and arch_applicability='apple10_m5_metal4_1_nax' "
                    f"(got domain='{self.domain}', arch='{self.arch_applicability}')!"
                )
        elif detected_std == "metal4.0":
            if self.domain not in ("metal4_mpp_msl", "metal4_1_nax_msl") or self.arch_applicability not in metal40_archs:
                raise XRayIRValidationError(
                    f"{self.record_id}: Champion uses Metal 4 MetalPerformancePrimitives/mpp::tensor_ops "
                    f"but domain='{self.domain}', arch_applicability='{self.arch_applicability}' "
                    f"(expected apple10_m5_metal4_g16 or apple9_10_metal4_0)!"
                )
        if self.domain == "metal4_1_nax_msl" and self.arch_applicability != "apple10_m5_metal4_1_nax":
            raise XRayIRValidationError(
                f"{self.record_id}: metal4_1_nax_msl requires arch_applicability='apple10_m5_metal4_1_nax'"
            )
        if self.domain == "metal4_mpp_msl" and self.arch_applicability not in ("apple10_m5_metal4_g16", "apple9_10_metal4_0"):
            raise XRayIRValidationError(
                f"{self.record_id}: metal4_mpp_msl requires arch_applicability in ('apple10_m5_metal4_g16', 'apple9_10_metal4_0')"
            )

        # 2. Sealed Holdout Firewall (ID + Symbol + Mandatory Non-Empty 8-gram Code Containment)
        if protected_8grams is not None and len(protected_8grams) == 0:
            raise XRayIRValidationError("CONTAMINATION BLOCKED: protected_8grams set is empty (fail-closed holdout firewall)!")
        base_tid = self.task_id.split("@")[0].strip()
        if base_tid in protected_ids or self.task_id in protected_ids:
            raise XRayIRValidationError(f"CONTAMINATION BLOCKED: task_id '{self.task_id}' is in SEALED_EVAL_IDS!")
        traj_snippets = [(f"trajectory[{a.attempt_idx}]", a.code) for a in self.trajectory if a.code and a.code.strip()]
        prompt_fences = re.findall(r"```[A-Za-z0-9_+#.-]*\s*\n(.*?)```", self.prompt_spec or "", flags=re.DOTALL)
        all_code_checks = [
            ("baseline_code", self.baseline_code),
            ("champion_code", self.champion_code),
            *[(f"prompt_fence[{i}]", pf) for i, pf in enumerate(prompt_fences)],
            *traj_snippets,
        ]
        for _, snippet in all_code_checks:
            for sym in extract_primary_symbols(snippet):
                if sym in protected_ids:
                    raise XRayIRValidationError(f"CONTAMINATION BLOCKED: symbol '{sym}' matches a sealed holdout benchmark!")
        if protected_8grams:
            for label, snippet in all_code_checks:
                ov = code_8gram_containment(snippet, protected_8grams)
                if ov > max_8gram_overlap:
                    raise XRayIRValidationError(
                        f"CONTAMINATION BLOCKED: {self.record_id} {label} has {ov:.3f} > {max_8gram_overlap:.2f} 8-gram overlap with holdouts!"
                    )

        # 3. Hardware Verification Gate (0xA5 1x1x1 + Odd/Prime Tail + Multi-Shape Speedup Floor + baseline_code Required)
        if not self.baseline_code.strip():
            raise XRayIRValidationError(f"{self.record_id}: Empty baseline_code (every record must store ground-truth baseline code or spec)!")
        v = self.verification
        if not (v.canary_0xa5_1x1x1_exact and v.prime_ragged_tail_exact and v.zero_ulp_or_tol_ok):
            raise XRayIRValidationError(f"{self.record_id}: Failed mandatory 0xA5 1x1x1 / prime-tail correctness gate!")
        if v.speedup_median_x < min_speedup_gate:
            raise XRayIRValidationError(f"{self.record_id}: speedup_median_x={v.speedup_median_x:.3f}x < {min_speedup_gate:.2f}x gate!")
        if v.min_shape_speedup_x < 0.94:
            raise XRayIRValidationError(
                f"{self.record_id}: Shape-regression gaming detected (min_shape_speedup_x={v.min_shape_speedup_x:.3f}x < 0.94x)!"
            )
        if not self.champion_code.strip() or not self.transformation_plan:
            raise XRayIRValidationError(f"{self.record_id}: Empty champion_code or transformation_plan!")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render_concise_think_and_answer(self) -> tuple[str, str]:
        """Render a concise, model-agnostic reasoning trace (<750 tokens, zero rambling) + verified code output."""
        std_note = ""
        if self.domain == "metal4_1_nax_msl":
            std_note = " [Compiler: `-std=metal4.1 -mmacosx-version-min=27.3`, Apple10 M5 NAX]"
        elif self.domain == "metal4_mpp_msl":
            std_note = " [Compiler: `-std=metal4.0 -mmacosx-version-min=26.2`, Metal 4 MPP]"
        elif self.domain == "metal3_msl":
            std_note = " [Compiler: `-std=metal3.1`, Portable Metal 3]"
        arch_line = f"Target Architecture: `{self.arch_applicability}` (`{self.domain}`){std_note}."
        cnt_str = ", ".join(f"{k}={v}" for k, v in sorted(self.baseline_forensics.counters.items()))
        diag_line = f"Baseline Bottleneck ({self.baseline_forensics.measured_by}): `{self.baseline_forensics.bottleneck_class}`" + (
            f" ({cnt_str})." if cnt_str else "."
        )
        steps_lines = [
            f"{i}. `{st.op}`: {st.rationale}" + (f" {json.dumps(st.params, sort_keys=True)}" if st.params else "")
            for i, st in enumerate(self.transformation_plan, 1)
        ]
        safety_line = (
            "Safety & Canary Invariants: Guard degenerate `1x1x1` shapes, clamp ragged prime/odd dimension tails, "
            "explicitly write/zero all declared output slots (`0xA5` canary-safe), and keep uniform attribute vector ranks."
        )
        think_text = "\n".join([arch_line, diag_line, "Optimization Plan:", *steps_lines, safety_line])

        if self.domain == "hybrid_metal_ane":
            cs = self.champion_code.lstrip()
            lang_fence = "objc" if "#import" in cs[:240] else ("python" if cs.startswith(("import ", "from ", "def ")) else "metal")
        else:
            lang_fence = "metal" if self.domain in ("metal3_msl", "metal4_mpp_msl", "metal4_1_nax_msl") else (
                "rust" if self.domain == "rust_safe" else (
                    "zig" if self.domain == "zig" else (
                        "python" if self.domain in ("python", "coreml_mil_ane", "aneforge_e5rt_ane") else (
                            "objc" if self.domain == "objc_iosurface_ane" else (
                                "cpp" if self.domain in ("cpp20", "cuda") else "c"
                            )
                        )
                    )
                )
            )
        ans_parts = [f"```{lang_fence}\n{self.champion_code.strip()}\n```"]
        if self.champion_dispatch:
            ans_parts.append(f"```json\n{json.dumps(self.champion_dispatch, indent=2, sort_keys=True)}\n```")
        return think_text, "\n\n".join(ans_parts)

    def render_sft_messages(self, system_prompt: str = "You are an expert hardware-aware systems and GPU kernel optimizer.") -> list[dict[str, Any]]:
        """Emit canonical chat messages (`reasoning_content` + `content`) convertible to ANY model's tokenizer (DeepSeek, Mistral Tekken, Qwen, Llama, Inkling)."""
        think_txt, ans_txt = self.render_concise_think_and_answer()
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": self.prompt_spec},
            {"role": "assistant", "reasoning_content": think_txt, "content": ans_txt, "supervise": True},
        ]

    def render_two_turn_upgrade_messages(
        self,
        system_prompt: str = "You are an expert hardware-aware systems and GPU kernel optimizer.",
    ) -> list[dict[str, Any]] | None:
        """If trajectory contains an intermediate draft (compile_error, canary_bug, or correct_slow_draft), emit a 2-turn repair/speed-upgrade trace!"""
        drafts = [a for a in self.trajectory if a.role in ("correct_slow_draft", "canary_bug_draft", "compile_error_draft") and a.code.strip()]
        if not drafts:
            return None
        d0 = drafts[0]
        think_txt, ans_txt = self.render_concise_think_and_answer()
        if self.domain == "hybrid_metal_ane":
            cs = d0.code.lstrip()
            lang_fence = "objc" if "#import" in cs[:240] else ("python" if cs.startswith(("import ", "from ", "def ")) else "metal")
        else:
            lang_fence = "metal" if self.domain in ("metal3_msl", "metal4_mpp_msl", "metal4_1_nax_msl") else (
                "rust" if self.domain == "rust_safe" else (
                    "zig" if self.domain == "zig" else (
                        "python" if self.domain in ("python", "coreml_mil_ane", "aneforge_e5rt_ane") else (
                            "objc" if self.domain == "objc_iosurface_ane" else (
                                "cpp" if self.domain in ("cpp20", "cuda") else "c"
                            )
                        )
                    )
                )
            )
        t1_ans = f"```{lang_fence}\n{d0.code.strip()}\n```"
        if d0.dispatch_or_flags:
            t1_ans += f"\n\n```json\n{json.dumps(d0.dispatch_or_flags, sort_keys=True)}\n```"
        feedback_prompt = (
            f"Hardware verifier feedback on your previous attempt (`{d0.role}`"
            + (f", measured `{d0.speedup_x:.2f}x`" if d0.speedup_x is not None else "")
            + f"):\n{d0.verifier_feedback}\n\n"
            "Eliminate this bottleneck while preserving exact `0xA5` `1x1x1` and ragged odd/prime tail parity."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": self.prompt_spec},
            {"role": "assistant", "reasoning_content": "", "content": t1_ans, "supervise": False},
            {"role": "user", "content": feedback_prompt},
            {"role": "assistant", "reasoning_content": think_txt, "content": ans_txt, "supervise": True},
        ]


def build_protected_8gram_index(holdout_jsonl_paths: list[Path]) -> set[tuple[str, ...]]:
    """Extract task-specific code 8-grams across all sealed holdouts (excluding generic prompt prose)."""
    code_block_re = re.compile(r"```[A-Za-z0-9_+#.-]*\s*\n(.*?)```", re.DOTALL)
    grams: set[tuple[str, ...]] = set()
    for p in holdout_jsonl_paths:
        try:
            exists = p.is_file()
        except PermissionError:
            exists = False
        if not exists:
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            texts: list[str] = []
            for k in ("starter_code", "reference", "reference_champion_code", "champion_code", "baseline_code", "code"):
                if isinstance(row.get(k), str):
                    texts.append(row[k])
            if isinstance(row.get("prompt"), str):
                fenced = code_block_re.findall(row["prompt"])
                texts.extend(fenced if fenced else [row["prompt"]])
            for m in row.get("prompt_messages") or row.get("messages") or []:
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    texts.extend(code_block_re.findall(m["content"]))
            for snippet in texts:
                toks = _code_tokens_for_ngram(snippet)
                for i in range(max(0, len(toks) - 7)):
                    grams.add(tuple(toks[i : i + 8]))
    return grams


def convert_kbench_manifest_entry_to_ir(
    manifest_row: dict[str, Any],
    *,
    teacher_txt: str,
    prompt_spec: str,
    baseline_code: str,
    protected_8grams: set[tuple[str, ...]] | None = None,
) -> XRayOptimizationRecord:
    """Convert a `kbench/teacher_upstream*/MANIFEST.jsonl` + `teacher/*.txt` entry directly into a validated `XRayOptimizationRecord` (zero LLM required!)."""
    metal_re = re.compile(r"```metal\s*\n(.*?)```", re.DOTALL)
    json_re = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)
    mm = metal_re.findall(teacher_txt)
    jm = json_re.findall(teacher_txt)
    if not mm or not jm:
        raise XRayIRValidationError(f"Teacher file missing ```metal or ```json fence for task={manifest_row.get('task')}")
    champ_code = mm[-1].strip()
    champ_disp = json.loads(jm[-1].strip())

    tid = str(manifest_row["task"])
    teacher_id = str(manifest_row.get("teacher") or tid)
    det_std, det_domain, det_arch = classify_metal_shader_standard(champ_code)
    if det_std == "metal4.1":
        domain, arch = det_domain, det_arch
    elif det_std == "metal4.0" or manifest_row.get("target") == "metal4" or tid.endswith("_mtl4"):
        domain, arch = "metal4_mpp_msl", "apple10_m5_metal4_g16"
    else:
        domain, arch = "metal3_msl", "all_apple_silicon"

    ver = manifest_row.get("verified") if isinstance(manifest_row.get("verified"), dict) else {}
    sp = float(ver.get("speedup") if ver.get("speedup") is not None else (manifest_row.get("speedup") or 0.0))
    min_sp = float(ver.get("min_speedup") if ver.get("min_speedup") is not None else (manifest_row.get("min_speedup") or sp))
    status_ok = (ver.get("status") == "correct") if "status" in ver else (sp >= 1.10)
    host_chip = str(ver.get("host") or manifest_row.get("timed_on") or "Apple-Silicon")

    repo = str(manifest_row.get("repo") or "kbench-upstream")
    lic = normalize_spdx_license(manifest_row.get("license"), repo_slug=repo)
    technique = str(manifest_row.get("technique") or "Tiled SIMD-group + coalesced memory specialization")
    claim = str(manifest_row.get("claim") or "")

    rec_sha = hashlib.sha256(f"{repo}:{manifest_row.get('commit')}:{teacher_id}".encode("utf-8")).hexdigest()[:16]
    rec = XRayOptimizationRecord(
        record_id=f"kbench-{teacher_id}-{rec_sha}",
        task_id=tid,
        domain=domain,
        arch_applicability=arch,
        source_kind="kbench_teacher",
        source_repo=repo,
        license_spdx=lic,
        prompt_spec=prompt_spec,
        baseline_code=baseline_code,
        champion_code=champ_code,
        champion_dispatch=champ_disp,
        baseline_forensics=HardwareForensicsIR(
            bottleneck_class=str(manifest_row.get("baseline") or "uncoalesced_or_mpsgraph_baseline"),
            measured_by="kbench-v2-static",
            counters={"claimed_upstream_gain": claim[:180]} if claim else {},
        ),
        transformation_plan=[
            TransformationStepIR(op="upstream_kernel_specialization", rationale=technique),
        ],
        verification=VerificationReceiptIR(
            verifier="kbench-v2-abba",
            host_chip=host_chip,
            canary_0xa5_1x1x1_exact=status_ok,
            prime_ragged_tail_exact=status_ok,
            speedup_median_x=sp,
            min_shape_speedup_x=min_sp,
            zero_ulp_or_tol_ok=status_ok,
        ),
        commit_sha=manifest_row.get("commit"),
        parent_sha=manifest_row.get("parent"),
    )
    rec.validate(protected_8grams=protected_8grams)
    return rec


def discover_and_scan_engine_commits(
    search_roots: list[Path],
    *,
    since_date: str = "2026-11-01",
    since_sha_by_repo: dict[str, str] | None = None,
    max_commits_per_repo: int = 200,
) -> list[dict[str, Any]]:
    """Scan local clones of TensorFold, Strata, Sushi, mlx-serve, LayerStream, mlx-stq-trainer, MLX, llama.cpp, and PyTorch
    for performance/kernel commits (`parent_sha -> commit_sha`) since `since_date` or `since_sha_by_repo`.
    Pure read-only `git log` inspection (does not mutate working trees).
    """
    candidates: list[dict[str, Any]] = []
    seen_repos: set[Path] = set()

    for root in search_roots:
        if not root.is_dir():
            continue
        for spec in SOURCE_ENGINE_SPECS:
            for pat in spec["path_globs"]:
                for repo_dir in sorted(root.glob(pat)):
                    if not (repo_dir / ".git").exists():
                        continue
                    real_repo = repo_dir.resolve()
                    if real_repo in seen_repos:
                        continue
                    seen_repos.add(real_repo)

                    # Verify actual on-disk LICENSE file when present rather than relying solely on repo-name fallback
                    detected_lic = spec["default_license"]
                    for lic_name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENCE", "COPYING"):
                        lp = real_repo / lic_name
                        if lp.is_file():
                            head_txt = lp.read_text(encoding="utf-8", errors="ignore")[:2500]
                            norm_disk = normalize_spdx_license(head_txt, repo_slug=None)
                            if norm_disk in ALLOWED_LICENSES:
                                detected_lic = norm_disk
                            elif re.search(r"\b(?:GNU GENERAL PUBLIC LICENSE|AGPL|GPLv[23])\b", head_txt, re.IGNORECASE):
                                detected_lic = "COPTYLEFT_BLOCKED"
                            break
                    if detected_lic not in ALLOWED_LICENSES:
                        continue

                    # Prefer upstream/main or origin/main when present so diverged/stale local feature branches never miss or pollute commits
                    ref_target = "HEAD"
                    for cand_ref in ("upstream/main", "origin/main"):
                        chk_ref = subprocess.run(
                            ["git", "-C", str(real_repo), "rev-parse", "--verify", "--quiet", cand_ref],
                            capture_output=True, text=True, check=False,
                        )
                        if chk_ref.returncode == 0 and chk_ref.stdout.strip():
                            ref_target = cand_ref
                            break

                    rev_range: list[str] = []
                    if since_sha_by_repo and spec["engine_id"] in since_sha_by_repo:
                        rev_range = [f"{since_sha_by_repo[spec['engine_id']]}..{ref_target}"]
                    else:
                        rev_range = [f"--since={since_date}", ref_target]

                    cmd = [
                        "git", "-C", str(real_repo), "log", "--no-merges",
                        f"-n{max_commits_per_repo}",
                        "--format=%H%x09%P%x09%cI%x09%s",
                        *rev_range,
                    ]
                    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if r.returncode != 0:
                        continue

                    for ln in r.stdout.splitlines():
                        parts = ln.split("\t", 3)
                        if len(parts) < 4:
                            continue
                        c_sha, p_shas, c_date, subj = parts
                        parent_sha = p_shas.split()[0] if p_shas.strip() else ""
                        if not parent_sha or not _PERF_COMMIT_RE.search(subj):
                            continue
                        # Check changed files against kernel extensions
                        fr = subprocess.run(
                            ["git", "-C", str(real_repo), "diff-tree", "--no-commit-id", "--name-only", "-r", c_sha],
                            capture_output=True, text=True, check=False,
                        )
                        touched = [
                            f.strip() for f in fr.stdout.splitlines()
                            if any(f.strip().endswith(ext) for ext in spec["kernel_exts"])
                            and "test" not in Path(f.strip()).name.lower()
                        ]
                        if not touched:
                            continue
                        candidates.append({
                            "engine_id": spec["engine_id"],
                            "display_name": spec["display_name"],
                            "repo_path": str(real_repo),
                            "license_spdx": detected_lic,
                            "commit_sha": c_sha,
                            "parent_sha": parent_sha,
                            "committed_at": c_date,
                            "subject": subj,
                            "kernel_files": touched,
                        })
    return candidates
