#!/usr/bin/env python3
"""Families 4, 5, & 6 (`108` Silicon-Verifiable `1T` + `2T` Failure->Fix Rows across `72` Distinct Tasks)
for the 240-Row Apple Silicon ANE + IOSurface Hybrid + NAX Mastery Pack.

Covers:
  - Family 4 (`44` rows: `28` 1T + `16` 2T):
      * 4A (`18` tasks, `10` with 2T = `28` rows): Single-source dual-path `#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)`
        hardware `mpp::tensor_ops::matmul2d` NAX (`Apple10` M5) + `#else` `Metal 3.1` `simdgroup_half8x8` (`<= 8 KiB` `threadgroup` SRAM
        for `Apple7` M1) with `#include <metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` strictly INSIDE
        `#if __METAL_VERSION__ >= 400`, `#include <metal_simdgroup_matrix>` inside `#else`, ragged `(M, N, K)` boundary safety, and
        valid `{"threads": [...], "grid": [...]}` dispatch JSON!
      * 4B (`10` tasks, `6` with 2T = `16` rows): Pure `--mode this-machine` `M5 Max` `Metal 4.0` NAX (`matmul2d` + `tensor_inline`)
        high-throughput fused kernels so modern M5 NAX performance stays razor-sharp!
  - Family 5 (`36` rows: `24` 1T + `12` 2T):
      * 5A (`8` tasks, `4` with 2T = `12` rows): `Apple7` (`M1`) 8 KB L1-safe `threadgroup` SRAM LUT preload + `half4`/`ushort4`
        explicit-attribute MSL kernels (eliminating CUDA-style missing `[[thread_*]]` parameter errors).
      * 5B (`8` tasks, `4` with 2T = `12` rows): `IOSurface` 64-byte stride pack/residual Metal kernels & narrow `S=1` decode
        `simd_sum` multi-row GEMV kernels (eliminating `S=1` threadgroup-underutilization traps).
      * 5C (`8` tasks, `4` with 2T = `12` rows): Runtime multi-silicon `pixels / eff_threads >= floor(chip)` crossover-gated
        Objective-C + Metal image/video stencil & filter pipelines (preventing 20-core `M1 Ultra` regressions while winning 4K!).
  - Family 6 (`28` rows: `20` 1T + `8` 2T):
      * Two-Mode (`this-machine` Peak Native vs `universal` Dual-Tier Runtime Dispatch) silicon planners and non-ANE (`LZ77`,
        `SIMD JSON`, `B-tree`) -> `cpu-xray` triage modules.
"""
from __future__ import annotations

import json
from typing import Any


SYS_DUAL_METAL_NAX = (
    "You are an Apple Silicon Metal 4.0 NAX (`Apple10` M5) and Metal 3.1 (`Apple7-Apple9` M1-M4) GPU kernel engineer. "
    "Always declare every `[[thread_position_in_threadgroup]]`, `[[threadgroup_position_in_grid]]`, `[[thread_index_in_simdgroup]]`, "
    "and `[[simdgroup_index_in_threadgroup]]` parameter explicitly on `kernel void`, guard `<metal_tensor>` and "
    "`<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` strictly inside `#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)`, "
    "keep `Apple7` `#else` `threadgroup` SRAM `<= 8 KiB`, and output a ```metal``` block followed by a ```json``` dispatch block "
    "containing top-level `\"threads\"` and `\"grid\"`."
)

SYS_METAL31_RUNTIME = (
    "You are an Apple Silicon Metal 3.1 & Objective-C accelerator engineer. Declare all Metal thread/grid attributes as explicit "
    "`kernel void` arguments, cache `>= 1 KB` lookup tables in `<= 8 KiB` `threadgroup` SRAM for `Apple7` 8 KB L1 safety, respect "
    "64-byte `IOSurface` row strides, and gate GPU dispatch on runtime work-per-CPU-thread crossovers."
)

SYS_TWO_MODE_PLANNER = (
    "You are the hardware routing planner for `metal-xray` and `xray-autopilot`, supporting two explicit modes: "
    "`this-machine` (`OPTIMIZE_FOR_THIS_MACHINE_ONLY`, `upstream_pr_safe=False`, maximum local native speed with unsplit M5 NAX & H17 ANE) "
    "and `universal` (`UNIVERSAL_APPLE_SILICON`, `upstream_pr_safe=True`, multi-tier runtime dispatch preserving M4/M5 peak fast-paths "
    "with M1-M3 safe chunking/fallbacks, redirecting integer/bitwise/B-tree workloads to `cpu-xray`)."
)


def _build_family4_dual_and_pure_nax_tasks() -> list[dict[str, Any]]:
    """28 Metal 4.0 NAX + Dual-Path Metal 4.0/3.1 tasks (16 with 2T = 44 rows)."""
    tasks: list[dict[str, Any]] = []

    # --- Subfamily 4A: Dual-Path `#if __METAL_VERSION__ >= 400` NAX + `#else` Metal 3.1 simdgroup_half8x8 (18 tasks, 10 with 2T) ---
    dual_specs = [
        ("acoust_proj_silu", "dual_acoustic_gemm_bias_silu", "silu", "unguarded_header_bug"),
        ("lidar_bev_gelu", "dual_bev_linear_bias_gelu", "gelu", "fake_tensor_handle_bug"),
        ("radar_pulse_relu", "dual_doppler_proj_bias_relu", "relu", "bad_dispatch_json_bug"),
        ("mri_coil_identity", "dual_coil_combine_linear", "none", "missing_simdgroup_hdr_bug"),
        ("seismic_mig_silu", "dual_wavefield_proj_silu", "silu", "over_8kb_sram_bug"),
        ("genomic_embed_relu", "dual_kmer_dense_bias_relu", "relu", "unguarded_header_bug"),
        ("astro_psf_gelu", "dual_psf_subspace_proj_gelu", "gelu", "fake_tensor_handle_bug"),
        ("speech_conformer_silu", "dual_conformer_pw_proj_silu", "silu", "missing_kernel_attr_bug"),
        ("sonar_stft_relu", "dual_stft_subband_linear_relu", "relu", "bad_dispatch_json_bug"),
        ("ct_recon_identity", "dual_sinogram_backproj_gemm", "none", "untransposed_b_bug"),
        ("chem_force_silu", "dual_forcefield_pair_proj_silu", "silu", None),
        ("fin_factor_gelu", "dual_risk_factor_gemm_gelu", "gelu", None),
        ("oct_denoise_relu", "dual_oct_spectral_proj_relu", "relu", None),
        ("hsi_band_silu", "dual_hyperspec_band_proj_silu", "silu", None),
        ("ecg_lead_gelu", "dual_cardiac_lead_gemm_gelu", "gelu", None),
        ("pose_joint_silu", "dual_skeleton_lift_proj_silu", "silu", None),
        ("ocr_glyph_relu", "dual_glyph_feature_gemm_relu", "relu", None),
        ("sar_focus_identity", "dual_sar_range_proj_linear", "none", None),
    ]
    epilogues = {
        "silu": ("acc / (1.0f + exp(-acc))", " + SiLU"),
        "gelu": ("0.5f * acc * (1.0f + precise::tanh(0.79788456f * (acc + 0.044715f * acc * acc * acc)))", " + GeLU"),
        "relu": ("max(acc, 0.0f)", " + ReLU"),
        "none": ("acc", ""),
    }

    for idx, (slug, kfn, epi_key, bug) in enumerate(dual_specs):
        epi_expr, epi_lbl = epilogues[epi_key]
        disp_obj = {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]}
        disp_str = json.dumps(disp_obj)

        base_msl = f'''#include <metal_stdlib>
using namespace metal;

struct Shape_{slug} {{
    uint rows_m;
    uint cols_n;
    uint inner_k;
}};

kernel void {kfn}(
    device const half* lhs_mat [[buffer(0)]],
    device const half* rhs_rows [[buffer(1)]],
    device const half* col_bias [[buffer(2)]],
    device half* dst_mat [[buffer(3)]],
    constant Shape_{slug}& cfg [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]]
) {{
    if (pos.x >= cfg.cols_n || pos.y >= cfg.rows_m) return;
    float acc = float(col_bias[pos.x]);
    ulong lhs_base = (ulong)pos.y * (ulong)cfg.inner_k;
    ulong rhs_base = (ulong)pos.x * (ulong)cfg.inner_k;
    for (uint j = 0; j < cfg.inner_k; ++j) {{
        acc = fma(float(lhs_mat[lhs_base + j]), float(rhs_rows[rhs_base + j]), acc);
    }}
    dst_mat[(ulong)pos.y * (ulong)cfg.cols_n + pos.x] = half({epi_expr});
}}'''

        champ_msl = f'''#include <metal_stdlib>
using namespace metal;

struct Shape_{slug} {{
    uint rows_m;
    uint cols_n;
    uint inner_k;
}};

inline float apply_epi_{slug}(float acc) {{
    return {epi_expr};
}}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

constant constexpr uint BM_{idx} = 32u;
constant constexpr uint BN_{idx} = 32u;
constant constexpr uint BK_{idx} = 32u;

kernel void {kfn}(
    device const half* lhs_mat [[buffer(0)]],
    device const half* rhs_rows [[buffer(1)]],
    device const half* col_bias [[buffer(2)]],
    device half* dst_mat [[buffer(3)]],
    constant Shape_{slug}& cfg [[buffer(4)]],
    uint2 grp_xy [[threadgroup_position_in_grid]],
    uint lane_lin [[thread_index_in_threadgroup]]
) {{
    const uint row_start = grp_xy.y * BM_{idx};
    const uint col_start = grp_xy.x * BN_{idx};
    if (row_start >= cfg.rows_m || col_start >= cfg.cols_n) return;

    const uint valid_m = min(BM_{idx}, cfg.rows_m - row_start);
    const uint valid_n = min(BN_{idx}, cfg.cols_n - col_start);

    threadgroup half tile_lhs[BM_{idx} * BK_{idx}];
    threadgroup half tile_rhs[BN_{idx} * BK_{idx}];
    threadgroup float tile_out[BM_{idx} * BN_{idx}];

    for (uint slot = lane_lin; slot < BM_{idx} * BN_{idx}; slot += 128u) {{
        tile_out[slot] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto view_l = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tile_lhs, dextents<int, 2>(32, 32));
    auto view_r = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tile_rhs, dextents<int, 2>(32, 32));
    auto view_o = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(tile_out, dextents<int, 2>(32, 32));
    matmul2d<
        matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>
    > nax_gemm;

    for (uint k_off = 0u; k_off < cfg.inner_k; k_off += BK_{idx}) {{
        const uint valid_k = min(BK_{idx}, cfg.inner_k - k_off);
        for (uint slot = lane_lin; slot < BM_{idx} * BK_{idx}; slot += 128u) {{
            uint lm = slot / BK_{idx};
            uint lk = slot % BK_{idx};
            tile_lhs[slot] = (lm < valid_m && lk < valid_k)
                ? lhs_mat[(ulong)(row_start + lm) * (ulong)cfg.inner_k + (ulong)(k_off + lk)]
                : half(0.0h);
            tile_rhs[slot] = (lm < valid_n && lk < valid_k)
                ? rhs_rows[(ulong)(col_start + lm) * (ulong)cfg.inner_k + (ulong)(k_off + lk)]
                : half(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nax_gemm.run(view_l, view_r, view_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    for (uint slot = lane_lin; slot < BM_{idx} * BN_{idx}; slot += 128u) {{
        uint lm = slot / BN_{idx};
        uint ln = slot % BN_{idx};
        if (lm < valid_m && ln < valid_n) {{
            float fused = apply_epi_{slug}(tile_out[slot] + float(col_bias[col_start + ln]));
            dst_mat[(ulong)(row_start + lm) * (ulong)cfg.cols_n + (ulong)(col_start + ln)] = half(fused);
        }}
    }}
}}

#else
#include <metal_simdgroup_matrix>

kernel void {kfn}(
    device const half* lhs_mat [[buffer(0)]],
    device const half* rhs_rows [[buffer(1)]],
    device const half* col_bias [[buffer(2)]],
    device half* dst_mat [[buffer(3)]],
    constant Shape_{slug}& cfg [[buffer(4)]],
    uint2 grp_xy [[threadgroup_position_in_grid]],
    uint lane_lin [[thread_index_in_threadgroup]],
    uint warp_idx [[simdgroup_index_in_threadgroup]]
) {{
    const uint row_start = grp_xy.y * 32u;
    const uint col_start = grp_xy.x * 32u;
    if (row_start >= cfg.rows_m || col_start >= cfg.cols_n) return;

    const uint valid_m = min(32u, cfg.rows_m - row_start);
    const uint valid_n = min(32u, cfg.cols_n - col_start);

    // 6144 B total SRAM <= 8192 B Apple7 M1 4-TGs/core budget
    threadgroup half smem_l[32 * 16];
    threadgroup half smem_rt[16 * 32];
    threadgroup float smem_acc[32 * 32];

    const uint sub_m = (warp_idx / 2u) * 16u;
    const uint sub_n = (warp_idx % 2u) * 16u;
    simdgroup_float8x8 sum_tl(0.0f), sum_tr(0.0f), sum_bl(0.0f), sum_br(0.0f);

    for (uint k_off = 0u; k_off < cfg.inner_k; k_off += 16u) {{
        const uint valid_k = min(16u, cfg.inner_k - k_off);
        for (uint slot = lane_lin; slot < 512u; slot += 128u) {{
            uint r_id = slot / 16u;
            uint c_id = slot % 16u;
            smem_l[slot] = (r_id < valid_m && c_id < valid_k)
                ? lhs_mat[(ulong)(row_start + r_id) * (ulong)cfg.inner_k + (ulong)(k_off + c_id)]
                : half(0.0h);
            smem_rt[c_id * 32u + r_id] = (r_id < valid_n && c_id < valid_k)
                ? rhs_rows[(ulong)(col_start + r_id) * (ulong)cfg.inner_k + (ulong)(k_off + c_id)]
                : half(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step_k = 0u; step_k < 16u; step_k += 8u) {{
            simdgroup_half8x8 frag_a0, frag_a1, frag_b0, frag_b1;
            simdgroup_load(frag_a0, smem_l + (sub_m + 0u) * 16u + step_k, 16u);
            simdgroup_load(frag_a1, smem_l + (sub_m + 8u) * 16u + step_k, 16u);
            simdgroup_load(frag_b0, smem_rt + step_k * 32u + (sub_n + 0u), 32u);
            simdgroup_load(frag_b1, smem_rt + step_k * 32u + (sub_n + 8u), 32u);
            simdgroup_multiply_accumulate(sum_tl, frag_a0, frag_b0, sum_tl);
            simdgroup_multiply_accumulate(sum_tr, frag_a0, frag_b1, sum_tr);
            simdgroup_multiply_accumulate(sum_bl, frag_a1, frag_b0, sum_bl);
            simdgroup_multiply_accumulate(sum_br, frag_a1, frag_b1, sum_br);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    simdgroup_store(sum_tl, smem_acc + (sub_m + 0u) * 32u + (sub_n + 0u), 32u);
    simdgroup_store(sum_tr, smem_acc + (sub_m + 0u) * 32u + (sub_n + 8u), 32u);
    simdgroup_store(sum_bl, smem_acc + (sub_m + 8u) * 32u + (sub_n + 0u), 32u);
    simdgroup_store(sum_br, smem_acc + (sub_m + 8u) * 32u + (sub_n + 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint slot = lane_lin; slot < 1024u; slot += 128u) {{
        uint lm = slot / 32u;
        uint ln = slot % 32u;
        if (lm < valid_m && ln < valid_n) {{
            float fused = apply_epi_{slug}(smem_acc[slot] + float(col_bias[col_start + ln]));
            dst_mat[(ulong)(row_start + lm) * (ulong)cfg.cols_n + (ulong)(col_start + ln)] = half(fused);
        }}
    }}
}}
#endif'''

        broken_resp, repair_msg = "", ""
        if bug == "unguarded_header_bug":
            b_msl = "#include <metal_tensor>\n" + champ_msl
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = (
                "Compilation under `-std=metal3.1` (`Apple7` M1) failed: `fatal error: 'metal_tensor' file not found`.\n"
                "Move `#include <metal_tensor>` and `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>` "
                "strictly INSIDE `#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)`."
            )
        elif bug == "fake_tensor_handle_bug":
            b_msl = champ_msl.replace(
                "auto view_l = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tile_lhs, dextents<int, 2>(32, 32));",
                "auto view_l = tensor_handle<half, dextents<2>>(tile_lhs, dextents<2>{32, 32});",
            )
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = (
                "`xcrun -sdk macosx metal -std=metal4.0` failed: `no template named 'tensor_handle'`.\n"
                "Use `tensor<threadgroup half, dextents<int, 2>, tensor_inline>(ptr, dextents<int, 2>(K_TILE, M_TILE))` "
                "and `matmul2d<matmul2d_descriptor(...), execution_simdgroups<4>> op; op.run(view_l, view_r, view_o);`."
            )
        elif bug == "bad_dispatch_json_bug":
            bad_j = json.dumps({"kernel": kfn, "dispatch": {"grid": [16, 16, 1], "threadgroup": [128, 1, 1]}})
            broken_resp = f"```metal\n{champ_msl}\n```\n\n```json\n{bad_j}\n```"
            repair_msg = (
                "Dispatch JSON parser failed: `Dispatch JSON must be an object containing top-level 'threads' and 'grid'`.\n"
                f"Emit `{disp_str}`."
            )
        elif bug == "missing_simdgroup_hdr_bug":
            b_msl = champ_msl.replace("#include <metal_simdgroup_matrix>\n", "")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "Metal 3.1 compilation failed: include `<metal_simdgroup_matrix>` inside the `#else` branch."
        elif bug == "over_8kb_sram_bug":
            b_msl = champ_msl.replace("threadgroup float smem_acc[32 * 32];", "threadgroup float smem_acc[64 * 64];")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = (
                "Apple7 (`M1`) occupancy check failed: `#else` `threadgroup` memory `18432 B > 8192 B` cap.\n"
                "Keep `#else` `smem_l + smem_rt + smem_acc <= 6144 B` (`32x16` half + `16x32` half + `32x32` float)."
            )
        elif bug == "missing_kernel_attr_bug":
            b_msl = champ_msl.replace("    uint2 grp_xy [[threadgroup_position_in_grid]],\n", "")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "MSL compile error: `use of undeclared identifier 'grp_xy'`. Pass `uint2 grp_xy [[threadgroup_position_in_grid]]` explicitly."
        elif bug == "untransposed_b_bug":
            b_msl = champ_msl.replace("smem_rt[c_id * 32u + r_id] =", "smem_rt[r_id * 16u + c_id] =")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = (
                "Ragged `67x99x96` parity failed (`max_err = 1.84`) on `#else` `Metal 3.1`: `rhs_rows` is `[N, K]`, "
                "so transpose into `smem_rt[c_id * 32u + r_id]` (`[16, 32]`) before `simdgroup_load`."
            )

        tasks.append({
            "task_id": f"m240_f4a_{idx:02d}_{slug}",
            "function_name": kfn,
            "domain": "metal4_mpp_msl",
            "fence": "metal",
            "verify_family": "f4a_dual_metal40_metal31",
            "verify_meta": {"kfn": kfn, "epi": epi_key, "dispatch": disp_obj},
            "system_prompt": SYS_DUAL_METAL_NAX,
            "prompt": (
                f"Optimize `{kfn}` (`C[m, n] = bias[n] + A[m, :] @ B[n, :]^T`{epi_lbl}, `A:[M,K]`, `B:[N,K]` FP16, ragged `(M,N,K)` safe) "
                "as a single-source `UNIVERSAL_APPLE_SILICON` shader compiling under BOTH `-std=metal4.0` (`M5` NAX "
                "`mpp::tensor_ops::matmul2d` with `tensor_inline`) AND `-std=metal3.1` (`M1..M4` `simdgroup_half8x8` using `<= 8 KiB` "
                "threadgroup SRAM). Output one ```metal``` block and one ```json``` dispatch block (`{\"threads\": ..., \"grid\": ...}`).\n\n"
                f"```metal\n{base_msl}\n```"
            ),
            "think": (
                "1. Guard `#include <metal_tensor>` and `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>` inside "
                "`#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)` so `-std=metal3.1` compiles cleanly on M1-M4.\n"
                "2. In the Metal 4.0 branch, stage predicated `32x32` tiles into `tgA`/`tgB`, wrap with `tensor<..., dextents<int, 2>, tensor_inline>`, "
                "and accumulate with `matmul2d<matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>>` (`transpose_right=true` since `B` is `[N, K]`).\n"
                "3. In `#else` (`Metal 3.1`), include `<metal_simdgroup_matrix>`, transpose `B` on load into `sBt[16 * 32]` (`6 KiB <= 8 KiB` total TG SRAM), "
                "accumulate `2x2` `simdgroup_float8x8` tiles across `4` simdgroups (`128` threads), apply bias" + epi_lbl + ", and emit top-level `threads`/`grid` JSON."
            ),
            "champion_code": champ_msl,
            "champion_dispatch": disp_obj,
            "has_2turn": bug is not None,
            "broken_draft_full": broken_resp,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 4B: Pure `--mode this-machine` M5 Max Metal 4.0 NAX Fused Kernels (10 tasks, 6 with 2T) ---
    nax_specs = [
        ("m5_nax_rmsnorm_proj", "nax_scaled_gemm_epilogue", "scale_vec", "fake_coop_copy_bug"),
        ("m5_nax_resadd_proj", "nax_residual_add_gemm", "res_add", "bad_extents_order_bug"),
        ("m5_nax_clamp_proj", "nax_clamped_logit_gemm", "softcap", "missing_mpp_ns_bug"),
        ("m5_nax_gated_scale", "nax_channel_gated_gemm", "scale_vec", "bad_dispatch_json_bug"),
        ("m5_nax_res_silu", "nax_residual_silu_gemm", "res_silu", "fake_coop_copy_bug"),
        ("m5_nax_affine_proj", "nax_affine_shift_gemm", "scale_vec", "missing_mpp_ns_bug"),
        ("m5_nax_score_cap", "nax_attention_softcap_gemm", "softcap", None),
        ("m5_nax_skip_fuse", "nax_skip_blend_gemm", "res_add", None),
        ("m5_nax_gain_proj", "nax_subband_gain_gemm", "scale_vec", None),
        ("m5_nax_act_skip", "nax_gated_skip_silu_gemm", "res_silu", None),
    ]
    for idx, (slug, kfn, mode_k, bug) in enumerate(nax_specs):
        disp_obj = {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]}
        disp_str = json.dumps(disp_obj)
        if mode_k == "scale_vec":
            extra_buf = "device const half* col_scale [[buffer(2)]],"
            base_ep = "acc * float(col_scale[pos_xy.x])"
            nax_ep = "accum_tile[slot] * float(col_scale[col_base + loc_n])"
        elif mode_k == "res_add":
            extra_buf = "device const half* skip_mat [[buffer(2)]],"
            base_ep = "acc + float(skip_mat[(ulong)pos_xy.y * (ulong)ext.width_n + pos_xy.x])"
            nax_ep = "accum_tile[slot] + float(skip_mat[(ulong)(row_base + loc_m) * (ulong)ext.width_n + (ulong)(col_base + loc_n)])"
        elif mode_k == "res_silu":
            extra_buf = "device const half* skip_mat [[buffer(2)]],"
            base_ep = "(acc / (1.0f + exp(-acc))) + float(skip_mat[(ulong)pos_xy.y * (ulong)ext.width_n + pos_xy.x])"
            nax_ep = "(accum_tile[slot] / (1.0f + exp(-accum_tile[slot]))) + float(skip_mat[(ulong)(row_base + loc_m) * (ulong)ext.width_n + (ulong)(col_base + loc_n)])"
        else:
            extra_buf = "device const half* col_scale [[buffer(2)]],"
            base_ep = "30.0f * precise::tanh((acc * float(col_scale[pos_xy.x])) / 30.0f)"
            nax_ep = "30.0f * precise::tanh((accum_tile[slot] * float(col_scale[col_base + loc_n])) / 30.0f)"

        base_msl = f'''#include <metal_stdlib>
using namespace metal;
struct Ext_{slug} {{ uint height_m; uint width_n; uint depth_k; }};
kernel void {kfn}(
    device const half* act_rows [[buffer(0)]],
    device const half* wgt_rows [[buffer(1)]],
    {extra_buf}
    device half* dst_out [[buffer(3)]],
    constant Ext_{slug}& ext [[buffer(4)]],
    uint2 pos_xy [[thread_position_in_grid]]
) {{
    if (pos_xy.x >= ext.width_n || pos_xy.y >= ext.height_m) return;
    float acc = 0.0f;
    for (uint j = 0; j < ext.depth_k; ++j) {{
        acc = fma(float(act_rows[(ulong)pos_xy.y * ext.depth_k + j]), float(wgt_rows[(ulong)pos_xy.x * ext.depth_k + j]), acc);
    }}
    dst_out[(ulong)pos_xy.y * ext.width_n + pos_xy.x] = half({base_ep});
}}'''

        champ_msl = f'''#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Ext_{slug} {{ uint height_m; uint width_n; uint depth_k; }};

kernel void {kfn}(
    device const half* act_rows [[buffer(0)]],
    device const half* wgt_rows [[buffer(1)]],
    {extra_buf}
    device half* dst_out [[buffer(3)]],
    constant Ext_{slug}& ext [[buffer(4)]],
    uint2 blk_id [[threadgroup_position_in_grid]],
    uint thr_id [[thread_index_in_threadgroup]]
) {{
    const uint row_base = blk_id.y * 32u;
    const uint col_base = blk_id.x * 32u;
    if (row_base >= ext.height_m || col_base >= ext.width_n) return;

    const uint rem_m = min(32u, ext.height_m - row_base);
    const uint rem_n = min(32u, ext.width_n - col_base);

    threadgroup half stage_act[32 * 32];
    threadgroup half stage_wgt[32 * 32];
    threadgroup float accum_tile[32 * 32];

    for (uint slot = thr_id; slot < 1024u; slot += 128u) accum_tile[slot] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ten_a = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(stage_act, dextents<int, 2>(32, 32));
    auto ten_w = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(stage_wgt, dextents<int, 2>(32, 32));
    auto ten_c = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(accum_tile, dextents<int, 2>(32, 32));
    matmul2d<
        matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>
    > nax_unit;

    for (uint k_step = 0u; k_step < ext.depth_k; k_step += 32u) {{
        const uint rem_k = min(32u, ext.depth_k - k_step);
        for (uint slot = thr_id; slot < 1024u; slot += 128u) {{
            uint loc_r = slot / 32u;
            uint loc_k = slot % 32u;
            stage_act[slot] = (loc_r < rem_m && loc_k < rem_k)
                ? act_rows[(ulong)(row_base + loc_r) * (ulong)ext.depth_k + (ulong)(k_step + loc_k)]
                : half(0.0h);
            stage_wgt[slot] = (loc_r < rem_n && loc_k < rem_k)
                ? wgt_rows[(ulong)(col_base + loc_r) * (ulong)ext.depth_k + (ulong)(k_step + loc_k)]
                : half(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nax_unit.run(ten_a, ten_w, ten_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    for (uint slot = thr_id; slot < 1024u; slot += 128u) {{
        uint loc_m = slot / 32u;
        uint loc_n = slot % 32u;
        if (loc_m < rem_m && loc_n < rem_n) {{
            dst_out[(ulong)(row_base + loc_m) * (ulong)ext.width_n + (ulong)(col_base + loc_n)] = half({nax_ep});
        }}
    }}
}}'''

        broken_resp, repair_msg = "", ""
        if bug == "fake_coop_copy_bug":
            b_msl = champ_msl.replace("nax_unit.run(ten_a, ten_w, ten_c);", "ten_c = nax_unit.run(ten_a, ten_w);")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "Xcode 27.3 `-std=metal4.0` error: `matmul2d::run` takes destination tensor `ten_c` as the 3rd argument (`nax_unit.run(ten_a, ten_w, ten_c);`) and returns `void`."
        elif bug == "bad_extents_order_bug":
            b_msl = champ_msl.replace("dextents<int, 2>(32, 32)", "dextents<2>{32, 32}")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "`xcrun metal -std=metal4.0` error: `dextents` requires `<IndexType, Rank>` (`dextents<int, 2>(ext0, ext1)`)."
        elif bug == "missing_mpp_ns_bug":
            b_msl = champ_msl.replace("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n", "")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "`xcrun metal -std=metal4.0` error: `no template named 'matmul2d'`. Include `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` and `using namespace mpp::tensor_ops;`."
        elif bug == "bad_dispatch_json_bug":
            broken_resp = f"```metal\n{champ_msl}\n```"
            repair_msg = f"Missing ```json``` dispatch block! Append `{disp_str}`."

        tasks.append({
            "task_id": f"m240_f4b_{idx:02d}_{slug}",
            "function_name": kfn,
            "domain": "metal4_mpp_msl",
            "fence": "metal",
            "verify_family": "f4b_pure_m5_nax",
            "verify_meta": {"kfn": kfn, "mode": mode_k, "dispatch": disp_obj},
            "system_prompt": SYS_DUAL_METAL_NAX,
            "prompt": (
                f"Optimize `{kfn}` in `--mode this-machine` for an Apple M5 Max (`40-core Apple10 NAX GPU`, `-std=metal4.0`) "
                "using `mpp::tensor_ops::matmul2d` (`execution_simdgroups<4>`) with `tensor_inline` threadgroup tiles and ragged "
                "`(M, N, K)` boundary checks. Emit one ```metal``` block and one ```json``` dispatch block.\n\n"
                f"```metal\n{base_msl}\n```"
            ),
            "think": (
                "1. Include `<metal_stdlib>`, `<metal_tensor>`, and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`using namespace mpp::tensor_ops;`).\n"
                "2. Stage predicated `32x32` tiles into `tgA`/`tgB`, wrap with `tensor<..., dextents<int, 2>, tensor_inline>`, run `matmul2d<..., execution_simdgroups<4>>` (`transpose_right=true`), and fuse the epilogue store."
            ),
            "champion_code": champ_msl,
            "champion_dispatch": disp_obj,
            "has_2turn": bug is not None,
            "broken_draft_full": broken_resp,
            "repair_followup": repair_msg,
        })

    return tasks


def _build_family5_apple7_lut_gemv_and_crossover_tasks() -> list[dict[str, Any]]:
    """24 Apple7 LUT, IOSurface-Metal, S=1 GEMV, & Runtime Thread-Ratio Crossover tasks (12 with 2T = 36 rows)."""
    tasks: list[dict[str, Any]] = []

    # --- Subfamily 5A: Apple7 8 KB L1-Safe Threadgroup LUT Preload Kernels (8 tasks, 4 with 2T) ---
    lut_specs = [
        ("pq_hdr10_tonemap", "lut10_pq_tonemap_apple7", 1024, "missing_attr_bug"),
        ("logc_cinema_grade", "lut10_cinema_curve_apple7", 1024, "device_gather_slow_bug"),
        ("ct_hounsfield_win", "lut12_hounsfield_window", 2048, "missing_barrier_bug"),
        ("gamma_srgb_10bit", "lut10_srgb_delinearize", 1024, "half8_ambig_bug"),
        ("ultrasound_tgc_lut", "lut10_log_compress_echo", 1024, None),
        ("raw_bayer_12bit_lut", "lut12_sensor_linearize", 2048, None),
        ("flir_thermal_10bit", "lut10_radiometric_remap", 1024, None),
        ("oct_speckle_10bit", "lut10_intensity_curve", 1024, None),
    ]
    for idx, (slug, kfn, lut_n, bug) in enumerate(lut_specs):
        mask_v = lut_n - 1
        disp_obj = {"threads": [16, 16, 1], "grid": ["ceil_div(W, 16)", "ceil_div(H, 16)", 1]}
        disp_str = json.dumps(disp_obj)
        base_msl = f'''#include <metal_stdlib>
using namespace metal;
struct Raster_{slug} {{ uint cols; uint rows; float blend_w; }};
kernel void {kfn}(
    device const ushort* raw_px [[buffer(0)]],
    device const half* lut_lo [[buffer(1)]],
    device const half* lut_hi [[buffer(2)]],
    device half* graded_px [[buffer(3)]],
    constant Raster_{slug}& rs [[buffer(4)]],
    uint2 px_xy [[thread_position_in_grid]]
) {{
    if (px_xy.x >= rs.cols || px_xy.y >= rs.rows) return;
    ulong flat = (ulong)px_xy.y * (ulong)rs.cols + px_xy.x;
    uint bin = uint(raw_px[flat]) & {mask_v}u;
    float v = rs.blend_w * float(lut_lo[bin]) + (1.0f - rs.blend_w) * float(lut_hi[bin]);
    graded_px[flat] = half(v);
}}'''

        champ_msl = f'''#include <metal_stdlib>
using namespace metal;

struct Raster_{slug} {{ uint cols; uint rows; float blend_w; }};

kernel void {kfn}(
    device const ushort* raw_px [[buffer(0)]],
    device const half* lut_lo [[buffer(1)]],
    device const half* lut_hi [[buffer(2)]],
    device half* graded_px [[buffer(3)]],
    constant Raster_{slug}& rs [[buffer(4)]],
    uint2 px_xy [[thread_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]]
) {{
    // {4 * lut_n} B <= 8192 B Apple7 L1-safe threadgroup LUT staging
    threadgroup half shared_lo[{lut_n}];
    threadgroup half shared_hi[{lut_n}];
    for (uint entry = local_id; entry < {lut_n}u; entry += 256u) {{
        shared_lo[entry] = lut_lo[entry];
        shared_hi[entry] = lut_hi[entry];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (px_xy.x >= rs.cols || px_xy.y >= rs.rows) return;
    const ulong flat = (ulong)px_xy.y * (ulong)rs.cols + (ulong)px_xy.x;
    const uint bin = uint(raw_px[flat]) & {mask_v}u;
    const float w0 = rs.blend_w;
    const float mapped = fma(w0, float(shared_lo[bin]), (1.0f - w0) * float(shared_hi[bin]));
    graded_px[flat] = half(mapped);
}}'''

        broken_resp, repair_msg = "", ""
        if bug == "missing_attr_bug":
            b_msl = champ_msl.replace(",\n    uint local_id [[thread_index_in_threadgroup]]", "")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "MSL compile error: `use of undeclared identifier 'local_id'`. Declare `uint local_id [[thread_index_in_threadgroup]]` explicitly."
        elif bug == "device_gather_slow_bug":
            broken_resp = f"```metal\n{base_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = f"Apple7 (`M1`) ABBA timing regressed (`0.98x`): random `device const half*` LUT gathers thrash M1's 8 KB L1 cache. Preload both `{lut_n}`-entry tables into `threadgroup half` SRAM (`{4 * lut_n} B <= 8 KiB`)."
        elif bug == "missing_barrier_bug":
            b_msl = champ_msl.replace("    threadgroup_barrier(mem_flags::mem_threadgroup);\n", "")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "Canary race mismatch: execute `threadgroup_barrier(mem_flags::mem_threadgroup);` after preloading LUTs and BEFORE any early out-of-bounds return!"
        elif bug == "half8_ambig_bug":
            b_msl = "typedef half half8 __attribute__((ext_vector_type(8)));\n" + champ_msl
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "MSL compile error: `reference to 'half8' is ambiguous`. Remove custom `half8` typedefs."

        tasks.append({
            "task_id": f"m240_f5a_{idx:02d}_{slug}",
            "function_name": kfn,
            "domain": "metal3_msl",
            "fence": "metal",
            "verify_family": "f5a_apple7_lut",
            "verify_meta": {"kfn": kfn, "lut_n": lut_n, "dispatch": disp_obj},
            "system_prompt": SYS_METAL31_RUNTIME,
            "prompt": (
                f"Optimize `{kfn}` (`{lut_n}`-entry dual FP16 LUT remap) for `UNIVERSAL_APPLE_SILICON` across `Apple7` (`M1`, "
                "8 KB data L1 cache per shader core) through `Apple10` (`M5`). Keep `threadgroup` memory `<= 8 KiB` and place "
                "`threadgroup_barrier` before any early out-of-bounds return. Emit one ```metal``` block and one ```json``` dispatch block.\n\n"
                f"```metal\n{base_msl}\n```"
            ),
            "think": (
                f"1. `2 * {lut_n} * 2 B = {4 * lut_n} B <= 8192 B`, fitting cleanly inside `threadgroup` SRAM on `Apple7`..`Apple10` without thrashing M1's 8 KB L1 cache.\n"
                f"2. Cooperatively preload `tg_a` and `tg_b` across all 256 threads, execute `threadgroup_barrier(mem_flags::mem_threadgroup)` BEFORE the `(gid.x >= fs.W || gid.y >= fs.H)` guard, and read from `tg_a[code]`/`tg_b[code]`."
            ),
            "champion_code": champ_msl,
            "champion_dispatch": disp_obj,
            "has_2turn": bug is not None,
            "broken_draft_full": broken_resp,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 5B: Narrow S=1 Decode `simd_sum` Multi-Row GEMV & 64B IOSurface Stride Fuse (8 tasks, 4 with 2T) ---
    gemv_specs = [
        ("s1_decode_qproj", "narrow_s1_gemv_bias", "gemv", "missing_simd_attr_bug"),
        ("s1_router_gate", "narrow_s1_router_gemv", "gemv", "min_ambig_bug"),
        ("s1_ssm_dt_proj", "narrow_s1_dt_linear", "gemv", "one_thread_per_row_slow_bug"),
        ("s1_audio_ar_step", "narrow_s1_ar_step_gemv", "gemv", None),
        ("ios_stride_res_add", "iosurface_stride64_resadd", "ios_stride", "packed_s_instead_of_stride_bug"),
        ("ios_stride_gated_pack", "iosurface_stride64_gate_fuse", "ios_stride", None),
        ("ios_stride_scale_unpack", "iosurface_stride64_scale_unpack", "ios_stride", None),
        ("s1_kv_compress_gemv", "narrow_s1_kv_down_gemv", "gemv", None),
    ]
    for idx, (slug, kfn, subk, bug) in enumerate(gemv_specs):
        if subk == "gemv":
            disp_obj = {"threads": [128, 1, 1], "grid": ["ceil_div(N, 4)", 1, 1]}
            disp_str = json.dumps(disp_obj)
            base_msl = f'''#include <metal_stdlib>
using namespace metal;
struct DecodeShape_{slug} {{ uint out_rows; uint in_cols; float scale_alpha; }};
kernel void {kfn}(
    device const half* mat_w [[buffer(0)]],
    device const half* vec_x [[buffer(1)]],
    device const half* row_bias [[buffer(2)]],
    device half* vec_y [[buffer(3)]],
    constant DecodeShape_{slug}& sh [[buffer(4)]],
    uint r_idx [[thread_position_in_grid]]
) {{
    if (r_idx >= sh.out_rows) return;
    float sum = 0.0f;
    for (uint c = 0; c < sh.in_cols; ++c) sum += float(mat_w[(ulong)r_idx * sh.in_cols + c]) * float(vec_x[c]);
    vec_y[r_idx] = half(sum * sh.scale_alpha + float(row_bias[r_idx]));
}}'''
            champ_msl = f'''#include <metal_stdlib>
using namespace metal;

struct DecodeShape_{slug} {{ uint out_rows; uint in_cols; float scale_alpha; }};

kernel void {kfn}(
    device const half* mat_w [[buffer(0)]],
    device const half* vec_x [[buffer(1)]],
    device const half* row_bias [[buffer(2)]],
    device half* vec_y [[buffer(3)]],
    constant DecodeShape_{slug}& sh [[buffer(4)]],
    uint grp_id [[threadgroup_position_in_grid]],
    uint warp_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {{
    const uint target_row = grp_id * 4u + warp_id;
    if (target_row >= sh.out_rows) return;
    device const half* row_ptr = mat_w + (ulong)target_row * (ulong)sh.in_cols;
    float partial = 0.0f;
    const uint aligned_cols = sh.in_cols & ~3u;
    for (uint col = simd_lane * 4u; col < aligned_cols; col += 128u) {{
        half4 w4 = *(reinterpret_cast<device const half4*>(row_ptr + col));
        half4 x4 = *(reinterpret_cast<device const half4*>(vec_x + col));
        partial = fma(float(w4.x), float(x4.x), partial);
        partial = fma(float(w4.y), float(x4.y), partial);
        partial = fma(float(w4.z), float(x4.z), partial);
        partial = fma(float(w4.w), float(x4.w), partial);
    }}
    for (uint col = aligned_cols + simd_lane; col < sh.in_cols; col += 32u) {{
        partial = fma(float(row_ptr[col]), float(vec_x[col]), partial);
    }}
    const float reduced = simd_sum(partial);
    if (simd_lane == 0u) {{
        vec_y[target_row] = half(fma(reduced, sh.scale_alpha, float(row_bias[target_row])));
    }}
}}'''
        else:
            disp_obj = {"threads": [32, 8, 1], "grid": ["ceil_div(S, 32)", "ceil_div(C, 8)", 1]}
            disp_str = json.dumps(disp_obj)
            base_msl = f'''#include <metal_stdlib>
using namespace metal;
struct PlanarPitch_{slug} {{ uint channels; uint seq_w; uint pitch_elems; float gain; }};
kernel void {kfn}(
    device const half* surf_fp16 [[buffer(0)]],
    device const float* skip_fp32 [[buffer(1)]],
    device float* dst_fp32 [[buffer(2)]],
    constant PlanarPitch_{slug}& pp [[buffer(3)]],
    uint2 xy [[thread_position_in_grid]]
) {{
    if (xy.x >= pp.seq_w || xy.y >= pp.channels) return;
    dst_fp32[xy.y * pp.seq_w + xy.x] = pp.gain * float(surf_fp16[xy.y * pp.pitch_elems + xy.x]) + skip_fp32[xy.y * pp.seq_w + xy.x];
}}'''
            champ_msl = f'''#include <metal_stdlib>
using namespace metal;

struct PlanarPitch_{slug} {{ uint channels; uint seq_w; uint pitch_elems; float gain; }};

kernel void {kfn}(
    device const half* surf_fp16 [[buffer(0)]],
    device const float* skip_fp32 [[buffer(1)]],
    device float* dst_fp32 [[buffer(2)]],
    constant PlanarPitch_{slug}& pp [[buffer(3)]],
    uint2 xy [[thread_position_in_grid]]
) {{
    if (xy.x >= pp.seq_w || xy.y >= pp.channels) return;
    const ulong surf_off = (ulong)xy.y * (ulong)pp.pitch_elems + (ulong)xy.x;
    const ulong pack_off = (ulong)xy.y * (ulong)pp.seq_w + (ulong)xy.x;
    dst_fp32[pack_off] = fma(pp.gain, float(surf_fp16[surf_off]), skip_fp32[pack_off]);
}}'''

        broken_resp, repair_msg = "", ""
        if bug == "missing_simd_attr_bug":
            b_msl = champ_msl.replace(",\n    uint simd_lane [[thread_index_in_simdgroup]]", "")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "MSL compile error: `use of undeclared identifier 'simd_lane'`. Pass `uint simd_lane [[thread_index_in_simdgroup]]` explicitly."
        elif bug == "min_ambig_bug":
            b_msl = champ_msl.replace("const uint aligned_cols = sh.in_cols & ~3u;", "const uint aligned_cols = min(sh.in_cols, int(sh.in_cols)) & ~3u;")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "MSL compile error: `call to 'min' is ambiguous` between `uint` and `int`. Keep operands `uint`."
        elif bug == "one_thread_per_row_slow_bug":
            broken_resp = f"```metal\n{base_msl}\n```\n\n```json\n{json.dumps({'threads':[64,1,1],'grid':['ceil_div(N,64)',1,1]})}\n```"
            repair_msg = "Narrow `S=1` GEMV achieved `1.00x`: 1 thread per row serializes the `in_cols` reduction. Assign 1 simdgroup (32 lanes) per row (`4` rows/TG, `half4` loads + `simd_sum`)."
        elif bug == "packed_s_instead_of_stride_bug":
            b_msl = champ_msl.replace("pp.pitch_elems", "pp.seq_w")
            broken_resp = f"```metal\n{b_msl}\n```\n\n```json\n{disp_str}\n```"
            repair_msg = "Canary `S=1, pitch_elems=32` failed (`max_err = 0.46`): 64-byte IOSurface rows use stride `pp.pitch_elems`, NOT `pp.seq_w`!"

        tasks.append({
            "task_id": f"m240_f5b_{idx:02d}_{slug}",
            "function_name": kfn,
            "domain": "metal3_msl",
            "fence": "metal",
            "verify_family": f"f5b_{subk}",
            "verify_meta": {"kfn": kfn, "dispatch": disp_obj},
            "system_prompt": SYS_METAL31_RUNTIME,
            "prompt": (
                f"Optimize `{kfn}` in Metal 3.1 (declaring all thread/simdgroup attributes explicitly and handling arbitrary "
                f"`K` / 64-byte `ios_stride_fp16` padding). Output one ```metal``` block and one ```json``` dispatch block.\n\n"
                f"```metal\n{base_msl}\n```"
            ),
            "think": (
                "1. Declare explicit `[[threadgroup_position_in_grid]]`, `[[simdgroup_index_in_threadgroup]]`, and `[[thread_index_in_simdgroup]]` scalar `uint` parameters.\n"
                "2. Coalesce reads across 32 lanes per row (`half4` + scalar tail + `simd_sum`) or index IOSurface buffers strictly by `d.ios_stride_fp16`."
            ),
            "champion_code": champ_msl,
            "champion_dispatch": disp_obj,
            "has_2turn": bug is not None,
            "broken_draft_full": broken_resp,
            "repair_followup": repair_msg,
        })

    # --- Subfamily 5C: Runtime Multi-Silicon Thread-Ratio Crossover Gated ObjC + Metal Pipelines (8 tasks, 4 with 2T) ---
    gate_specs = [
        ("mcstf_bilateral_gate", "eval_gated_bilateral_luma", "ns_proc_undeclared_bug"),
        ("av1_wiener_tap_gate", "run_gated_wiener5_plane", "no_20t_hd_crossover_bug"),
        ("hevc_sao_band_gate", "apply_gated_sao_offset_plane", "stride_pitch_bug"),
        ("prores_chroma_up_gate", "exec_gated_chroma422_upsample", "ns_proc_undeclared_bug"),
        ("dnxhd_sharpen_gate", "eval_gated_unsharp_10bit", None),
        ("vvc_alf_diamond_gate", "run_gated_alf_diamond5", None),
        ("vp9_loop_blend_gate", "apply_gated_temporal_blend", None),
        ("jpegxl_epf_edge_gate", "exec_gated_edge_preserving_3x3", None),
    ]
    for idx, (slug, fn, bug) in enumerate(gate_specs):
        base_code = f'''#include <stdint.h>
void {fn}(const uint16_t* src, uint16_t* dst, int W, int H, int stride, int cpu_threads) {{
    (void)cpu_threads;
    for (int y = 0; y < H; ++y) {{
        int ym = (y > 0) ? (y - 1) : 0;
        int yp = (y + 1 < H) ? (y + 1) : (H - 1);
        for (int x = 0; x < W; ++x) {{
            int xm = (x > 0) ? (x - 1) : 0;
            int xp = (x + 1 < W) ? (x + 1) : (W - 1);
            uint32_t acc = 4u * src[y * stride + x] + src[ym * stride + x] + src[yp * stride + x] + src[y * stride + xm] + src[y * stride + xp];
            dst[y * stride + x] = (uint16_t)((acc + 4u) >> 3);
        }}
    }}
}}'''

        champ_code = f'''#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <sys/sysctl.h>

static void _neon_rows_{slug}(const uint16_t* src, uint16_t* dst, int W, int H, int stride, int threads) {{
    int n_workers = (threads > 1) ? threads : 1;
    if (H < 64) n_workers = 1;
    int rows_per = (H + n_workers - 1) / n_workers;
    dispatch_apply((size_t)n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {{
        int y0 = (int)tid * rows_per;
        int y1 = y0 + rows_per;
        if (y1 > H) y1 = H;
        for (int y = y0; y < y1; ++y) {{
            const uint16_t* r_c = src + (size_t)y * stride;
            const uint16_t* r_u = src + (size_t)((y > 0) ? (y - 1) : 0) * stride;
            const uint16_t* r_d = src + (size_t)((y + 1 < H) ? (y + 1) : (H - 1)) * stride;
            uint16_t* out = dst + (size_t)y * stride;
            int x = 0;
            if (W >= 10) {{
                out[0] = (uint16_t)((4u * r_c[0] + r_u[0] + r_d[0] + r_c[0] + r_c[1] + 4u) >> 3);
                for (x = 1; x + 8 < W; x += 8) {{
                    uint16x8_t vc = vld1q_u16(r_c + x);
                    uint16x8_t vu = vld1q_u16(r_u + x);
                    uint16x8_t vd = vld1q_u16(r_d + x);
                    uint16x8_t vl = vld1q_u16(r_c + x - 1);
                    uint16x8_t vr = vld1q_u16(r_c + x + 1);
                    uint16x8_t sum = vaddq_u16(vshlq_n_u16(vc, 2), vaddq_u16(vaddq_u16(vu, vd), vaddq_u16(vl, vr)));
                    vst1q_u16(out + x, vrshrq_n_u16(sum, 3));
                }}
            }}
            for (; x < W; ++x) {{
                int xm = (x > 0) ? (x - 1) : 0;
                int xp = (x + 1 < W) ? (x + 1) : (W - 1);
                uint32_t acc = 4u * r_c[x] + r_u[x] + r_d[x] + r_c[xm] + r_c[xp];
                out[x] = (uint16_t)((acc + 4u) >> 3);
            }}
        }}
    }});
}}

void {fn}(const uint16_t* src, uint16_t* dst, int W, int H, int stride, int cpu_threads) {{
    int eff_t = (cpu_threads > 0) ? cpu_threads : (int)[[NSProcessInfo processInfo] activeProcessorCount];
    long pixels = (long)W * (long)H;
    // Runtime crossover gate: on tiny frames OR high-thread Ultra hosts (e.g. 720p @ 20T -> 46k px/thread),
    // stay on zero-launch-overhead multithreaded NEON; offload to cached Metal GPU on 4K / low-thread calls!
    if (pixels < 1500000L || (pixels / (eff_t > 0 ? eff_t : 1)) < 350000L) {{
        _neon_rows_{slug}(src, dst, W, H, stride, eff_t);
        return;
    }}
    @autoreleasepool {{
        static id<MTLDevice> dev = nil;
        static id<MTLCommandQueue> q = nil;
        static id<MTLComputePipelineState> pso = nil;
        static dispatch_once_t once;
        dispatch_once(&once, ^{{
            dev = MTLCreateSystemDefaultDevice();
            if (dev) {{
                q = [dev newCommandQueue];
                NSError* e = nil;
                NSString* ms = @"#include <metal_stdlib>\\nusing namespace metal;\\nstruct P {{ int W; int H; int st; }};\\n"
                               @"kernel void k5(device const ushort* s [[buffer(0)]], device ushort* d [[buffer(1)]], "
                               @"constant P& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {{"
                               @"if ((int)gid.x >= p.W || (int)gid.y >= p.H) return; "
                               @"int x = (int)gid.x, y = (int)gid.y; "
                               @"int ym = max(y - 1, 0), yp = min(y + 1, p.H - 1), xm = max(x - 1, 0), xp = min(x + 1, p.W - 1); "
                               @"uint acc = 4u * uint(s[y * p.st + x]) + uint(s[ym * p.st + x]) + uint(s[yp * p.st + x]) + uint(s[y * p.st + xm]) + uint(s[y * p.st + xp]); "
                               @"d[y * p.st + x] = ushort((acc + 4u) >> 3); }}";
                id<MTLLibrary> lib = [dev newLibraryWithSource:ms options:nil error:&e];
                if (lib) pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k5"] error:&e];
            }}
        }});
        if (!pso) {{
            _neon_rows_{slug}(src, dst, W, H, stride, eff_t);
            return;
        }}
        size_t bytes = (size_t)H * (size_t)stride * sizeof(uint16_t);
        id<MTLBuffer> bs = [dev newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bd = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        int p[3] = {{W, H, stride}};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bd offset:0 atIndex:1];
        [enc setBytes:p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)W + 15) / 16, ((NSUInteger)H + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const uint16_t* g_out = (const uint16_t*)bd.contents;
        for (int y = 0; y < H; ++y) memcpy(dst + (size_t)y * stride, g_out + (size_t)y * stride, (size_t)W * sizeof(uint16_t));
    }}
}}'''

        broken_code, repair_msg = "", ""
        if bug == "ns_proc_undeclared_bug":
            broken_code = champ_code.replace("(int)[[NSProcessInfo processInfo] activeProcessorCount]", "NSGetActiveProcessorCount()")
            repair_msg = "Clang failed: `error: use of undeclared identifier 'NSGetActiveProcessorCount'`. Use `(int)[[NSProcessInfo processInfo] activeProcessorCount]`."
        elif bug == "no_20t_hd_crossover_bug":
            broken_code = champ_code.replace("if (pixels < 1500000L || (pixels / (eff_t > 0 ? eff_t : 1)) < 350000L)", "if (pixels < 50000L)")
            repair_msg = "Multi-silicon check regressed on `1280x720 @ 20 threads` (`0.48x` on 20-core M1 Ultra): gate GPU offload on `pixels >= 1500000 && (pixels / eff_t) >= 350000`, keeping 720p@20T on multithreaded NEON!"
        elif bug == "stride_pitch_bug":
            broken_code = champ_code.replace("memcpy(dst + (size_t)y * stride, g_out + (size_t)y * stride, (size_t)W * sizeof(uint16_t));", "memcpy(dst, g_out, bytes);")
            repair_msg = "Bit-exact canary failed on padded `stride = 263 > W = 256`: only copy `W` active pixels per row so caller padding sentinels `[W..stride)` are untouched!"

        tasks.append({
            "task_id": f"m240_f5c_{idx:02d}_{slug}",
            "function_name": fn,
            "domain": "hybrid_metal_ane",
            "fence": "objc",
            "verify_family": "f5c_crossover_stencil",
            "verify_meta": {"fn": fn},
            "system_prompt": SYS_METAL31_RUNTIME,
            "prompt": (
                f"Accelerate `{fn}` (bit-exact 10-bit 5-tap cross filter, `stride >= W` preserving padding `[W..stride)`) "
                "across M1 (8c), M1 Ultra (20c), and M5 Max using multithreaded ARM64 NEON (`dispatch_apply` + `vrshrq_n_u16`) "
                "for tiny/high-thread regimes (`256x144 @ 8T`, `1280x720 @ 20T`) and a cached Metal GPU pipeline for 4K "
                "low-thread regimes (`3840x2160 @ 2T`) with zero regression on any regime. Return one ```objc``` block.\n\n"
                f"```c\n{base_code}\n```"
            ),
            "think": (
                "1. Vectorize the 5-tap cross filter in ARM64 NEON (`vshlq_n_u16(vc, 2)` + neighbors + `vrshrq_n_u16(sum, 3)` equals `(acc + 4) >> 3` bit-exactly for 10-bit inputs!) across `dispatch_apply` workers.\n"
                "2. Gate Metal GPU offload on `pixels >= 1,500,000 && (pixels / eff_t) >= 350,000` so `720p @ 20T` never pays Metal buffer copy overhead.\n"
                "3. Copy only `W` elements per row so `dst[y*stride + W .. stride-1]` padding bytes remain untouched."
            ),
            "champion_code": champ_code,
            "has_2turn": bug is not None,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })

    return tasks


def _build_family6_two_mode_planner_and_triage_tasks() -> list[dict[str, Any]]:
    """20 Two-Mode (`this-machine` vs `universal`) Silicon Planner & Non-ANE Triage tasks (8 with 2T = 28 rows)."""
    tasks: list[dict[str, Any]] = []
    for idx in range(20):
        fn = f"route_silicon_autopilot_v{idx + 1}"
        s_star_m5 = 32 if idx % 2 == 0 else 24
        u_bw_cap = 0.85 if idx % 2 == 0 else 0.82
        has_2t = idx < 8
        champ_code = f'''from typing import Any

def {fn}(jobs: list[dict[str, Any]], host: dict[str, Any], mode: str = "this-machine") -> list[dict[str, Any]]:
    gen = int(host.get("silicon_gen", 1))
    has_nax = bool(host.get("has_metal4_nax", gen >= 5))
    host_chunk = 12288 if gen <= 3 else 24576
    s_star = {s_star_m5} if gen >= 5 else (16 if host.get("gpu_cores", 8) >= 16 else 8)
    local_mode = (mode == "this-machine")
    out: list[dict[str, Any]] = []

    for jb in jobs:
        name = str(jb["name"])
        kind = str(jb["kind"])
        H = int(jb.get("H", 1024))
        S = int(jb.get("S", 1))
        u_bw = float(jb.get("u_bw", 0.5))

        if kind in ("lz77_bitwise", "simd_json_mask", "btree_cursor"):
            out.append({{
                "name": name,
                "backend": "CPU_XRAY",
                "chunk_channels": H,
                "scope": "NOT_ANE_ELIGIBLE_USE_CPU_XRAY",
                "upstream_pr_safe": True,
                "dual_tier": False,
            }})
            continue

        scope = "OPTIMIZE_FOR_THIS_MACHINE_ONLY" if local_mode else "UNIVERSAL_APPLE_SILICON"
        pr_safe = not local_mode
        chunk = min(H, host_chunk) if local_mode else (12288 if H > 16384 else H)
        dual_tier = (not local_mode) and (H > 16384 and gen >= 4)

        if S == 1 or S < s_star:
            backend = "METAL4_NAX_GPU" if (has_nax and S == 1) else ("CPU_AMX" if S > 1 else "METAL_GPU")
        elif kind == "dual_trunk_sidecar" and u_bw < {u_bw_cap}:
            backend = "HYBRID_CONCURRENT_ANE_GPU"
        elif kind == "dual_trunk_sidecar":
            backend = "METAL4_NAX_GPU" if has_nax else "METAL_GPU"
        else:
            backend = "ANE_ZERO_COPY"

        out.append({{
            "name": name,
            "backend": backend,
            "chunk_channels": chunk,
            "scope": scope,
            "upstream_pr_safe": pr_safe,
            "dual_tier": dual_tier,
        }})
    return out'''

        broken_code = ""
        repair_msg = ""
        if has_2t:
            if idx % 2 == 0:
                broken_code = champ_code.replace('local_mode = (mode == "this-machine")', "local_mode = False")
                repair_msg = (
                    "Two-mode router test failed: default `mode='this-machine'` returned `upstream_pr_safe=True` and forced `12288` "
                    "M1 chunking on an M5 Max! Honor `mode == 'this-machine'` (`OPTIMIZE_FOR_THIS_MACHINE_ONLY`, `upstream_pr_safe=False`, `host_chunk=24576`)."
                )
            else:
                broken_code = champ_code.replace('"CPU_XRAY"', '"ANE_ZERO_COPY"')
                repair_msg = "Non-ANE triage failed: `lz77_bitwise` / `simd_json_mask` / `btree_cursor` must route to `CPU_XRAY` (`NOT_ANE_ELIGIBLE_USE_CPU_XRAY`), never ANE!"

        tasks.append({
            "task_id": f"m240_f6a_{idx:02d}_twomode_router",
            "function_name": fn,
            "domain": "hybrid_metal_ane",
            "fence": "python",
            "verify_family": "f6a_twomode_router",
            "verify_meta": {"fn": fn, "s_star_m5": s_star_m5, "u_bw_cap": u_bw_cap},
            "system_prompt": SYS_TWO_MODE_PLANNER,
            "prompt": (
                f"Implement `{fn}(jobs, host, mode='this-machine')` in Python for `xray-autopilot` / `metal-xray`:\n"
                "1. Redirect `kind in {'lz77_bitwise', 'simd_json_mask', 'btree_cursor'}` to `backend='CPU_XRAY'`, "
                "`scope='NOT_ANE_ELIGIBLE_USE_CPU_XRAY'`, `upstream_pr_safe=True`, `dual_tier=False`.\n"
                "2. In `mode='this-machine'` (default), stamp `scope='OPTIMIZE_FOR_THIS_MACHINE_ONLY'`, `upstream_pr_safe=False`, "
                "`dual_tier=False`, and `chunk_channels = min(H, 12288 if silicon_gen <= 3 else 24576)`.\n"
                "3. In `mode='universal'`, stamp `scope='UNIVERSAL_APPLE_SILICON'`, `upstream_pr_safe=True`, "
                "`chunk_channels = 12288 if H > 16384 else H`, and `dual_tier = (H > 16384 and silicon_gen >= 4)`.\n"
                f"4. Use `s_star = {s_star_m5}` on `silicon_gen >= 5`, `16` when `gpu_cores >= 16`, else `8`: for `S == 1`, pick "
                "`'METAL4_NAX_GPU'` if `has_metal4_nax` else `'METAL_GPU'`; for `1 < S < s_star`, pick `'CPU_AMX'`; for `S >= s_star`, "
                f"pick `'HYBRID_CONCURRENT_ANE_GPU'` when `kind == 'dual_trunk_sidecar'` and `u_bw < {u_bw_cap}`, GPU when `u_bw >= {u_bw_cap}`, "
                "and `'ANE_ZERO_COPY'` otherwise. Return one ```python``` block."
            ),
            "think": (
                "1. Separate non-ANE integer/bitwise/B-tree jobs first -> `CPU_XRAY`.\n"
                "2. Branch cleanly on `mode == 'this-machine'` (uncompromised local `24576` H16/H17 chunking, `upstream_pr_safe=False`) vs "
                "`mode == 'universal'` (`12288` M1-M3 safe chunk + `dual_tier=True` on `gen >= 4` when `H > 16384`).\n"
                f"3. Apply `S == 1`, `S < s_star` (`{s_star_m5}`/16/8), and `u_bw < {u_bw_cap}` hybrid DRAM headroom gates."
            ),
            "champion_code": champ_code,
            "has_2turn": has_2t,
            "broken_draft": broken_code,
            "repair_followup": repair_msg,
        })
    return tasks


def get_families_4_to_6_tasks() -> list[dict[str, Any]]:
    return (
        _build_family4_dual_and_pure_nax_tasks()
        + _build_family5_apple7_lut_gemv_and_crossover_tasks()
        + _build_family6_two_mode_planner_and_triage_tasks()
    )
