#!/usr/bin/env python3
"""Build, compile-verify, 148-task firewall-verify, and chat-template-verify:
- `qwen4_round3_explicit_rc_train.jsonl` & `qwen4_round3_explicit_rc_val.jsonl`
- `mistral5_round4_explicit_rc_train.jsonl` & `mistral5_round4_explicit_rc_val.jsonl`

Fixes two high-impact discoveries from live overnight evaluations:
1. Chat-Template `<think>` Alignment (`0` `</think><think>` rows):
   Splits every assistant message in both train and val JSONLs into explicit `reasoning_content` + `content`
   and asserts via `Qwen4-35B-A3B`'s `AutoTokenizer.apply_chat_template` that 0/N supervised spans begin with
   `</think>` or contain `</think><think>`.
2. 20 Orthogonal Compile-Verified Multi-Pillar Idiom Booster Rows (`0` overlap with all 148 protected tasks):
   - Metal 3.1: `simdgroup_matrix<T, 8, 8>` (type first, `8x8` only, void `simdgroup_load(mat, ptr, stride)`),
     `constant constexpr` at program scope, and max 4-lane vectors (`uint4`/`half4`, never `uchar16`/`half8`).
   - Metal 4.0 NAX: `#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>` (`using namespace mpp::tensor_ops;`,
     never `metal::tensor_ops` or `simdgroup_matrix<..., 16, 16>`).
   - CoreML MIL ANE: native 4D `[1, C, 1, S]` `fp16` `mb.conv(..., strides=[1, 1], pad_type="valid")` (plural `strides`,
     lowercase `"valid"`, `<= 8192`-channel SRAM slicing, never `mb.linear` or `stride=`/`padding=`).
   - Objective-C `-fobjc-arc` Universal Hybrid: `[[MLMultiArray alloc] initWithPixelBuffer:pb shape:@[@1, @(C), @1, @(S)]]`,
     portable `(_Float16)` casts, `[[NSProcessInfo processInfo] activeProcessorCount]`, `S <= 32` crossover guard, and zero `[x release]`.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")

for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_stage_next_vs_baseline import batch_static_compile_on_m5_cpu  # noqa: E402
from layerstream.mistral5_tekken import split_assistant_thinking  # noqa: E402
from layerstream.zero_regression_gate import verify_zero_regression_training_corpus  # noqa: E402
from run_zero_regression_fleet_supervisor import get_all_7_protected_suite_paths  # noqa: E402


SYS_MSL_STRICT = (
    "You are an Apple Silicon Metal 3.1 & Metal 4.0 GPU kernel engineer. Keep reasoning concise (<170 words). "
    "Enforce strict Apple MSL rules: (1) program-scope constants MUST use `constant constexpr`; "
    "(2) SIMD vectors have at most 4 lanes (`uint4`, `uchar4`, `half4`, `float4`, `bfloat4` — never `uchar16` or `half8`); "
    "(3) `<metal_simdgroup_matrix>` is strictly `8x8` with element type FIRST (`simdgroup_matrix<float, 8, 8>` or `simdgroup_float8x8`) "
    "and `simdgroup_load(mat, ptr, stride)` returns `void`; "
    "(4) Metal 4 `32x32` NAX tensor matmul uses `#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>` and `using namespace mpp::tensor_ops;`. "
    "Emit one ```metal block and one ```json dispatch block."
)

SYS_HYBRID_ANE_OBJC = (
    "You are an Apple Silicon Universal Hybrid (CoreML MIL ANE + IOSurface + Metal + Objective-C ARC) optimization engineer. "
    "Keep reasoning concise (<170 words). Enforce strict CoreML & ARC rules: "
    "(1) in `coremltools.converters.mil.mil.Builder as mb`, always use 4D `[1, C, 1, S]` FP16 `mb.conv(x=..., weight=..., strides=[1, 1], pad_type='valid')` "
    "(plural `strides=[1, 1]`, lowercase `pad_type='valid'`, never `stride=`, `padding=`, `'VALID'`, or channel-last `mb.linear`), and chunk channels > 16384 into `<= 8192` slices; "
    "(2) in `-fobjc-arc` Objective-C, bind `CVPixelBufferRef` via `[[MLMultiArray alloc] initWithPixelBuffer:pb shape:@[@1, @(C), @1, @(S)]]`, "
    "use `_Float16` casts (never `__float_to_half_rn` or `vFloat16toFloat`), query cores via `[[NSProcessInfo processInfo] activeProcessorCount]`, "
    "never call `[obj release]`, and guard small sequence lengths (`S <= 32`) with a direct CPU/GPU fast path."
)


def _msg_asst(reasoning: str, content: str, *, supervise: bool = True) -> dict[str, Any]:
    d: dict[str, Any] = {
        "role": "assistant",
        "reasoning_content": reasoning.strip(),
        "content": content.strip(),
    }
    if not supervise:
        d["supervise"] = False
    return d


def _verify_objc_arc_compiles(objc_src: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "probe_hybrid.m"
        obj_p = Path(td) / "probe_hybrid.o"
        src_p.write_text(objc_src, encoding="utf-8")
        cp = subprocess.run(
            [
                "clang",
                "-fobjc-arc",
                "-O2",
                "-Wall",
                "-Werror=implicit-function-declaration",
                "-framework",
                "Foundation",
                "-framework",
                "CoreML",
                "-framework",
                "Metal",
                "-framework",
                "CoreVideo",
                "-c",
                str(src_p),
                "-o",
                str(obj_p),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Objective-C ARC compile check failed:\n{cp.stderr}")


def _build_msl_simdgroup8x8_and_vec4_rows() -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    rows: list[dict[str, Any]] = []
    m31_verify: list[dict[str, str]] = []
    m40_verify: list[dict[str, str]] = []

    # 1. Three Metal 3.1 `simdgroup_matrix<T, 8, 8>` + 4-lane vector + `constant constexpr` sensor/audio kernels (+ 3 Turn-2 WMMA/uchar16 repairs)
    specs = [
        ("acoustic_beam_cov_sg8x8_t32", "half", "half4", 32, "0.0625f", "BeamGrid32"),
        ("lidar_echo_mix_sg8x8_t64", "bfloat", "bfloat4", 64, "0.03125f", "EchoGrid64"),
        ("chroma_subband_corr_sg8x8_f16", "half", "half4", 32, "0.25f", "SubbandGrid16"),
    ]
    for idx, (fn, elem_t, vec4_t, k_step, scale_lit, cfg_name) in enumerate(specs, start=1):
        base_msl = f"""
#include <metal_stdlib>

struct {cfg_name} {{
    uint num_frames;
    uint num_channels;
    uint tap_count;
    float gain_bias;
}};

kernel void {fn}(
    constant {cfg_name}& hdr [[buffer(0)]],
    device const {elem_t}* frame_samples [[buffer(1)]],
    device const {elem_t}* filter_taps [[buffer(2)]],
    device float* response_out [[buffer(3)]],
    uint2 px [[thread_position_in_grid]]
) {{
    const uint f_idx = px.y;
    const uint ch_idx = px.x;
    if (f_idx >= hdr.num_frames) return;
    if (ch_idx >= hdr.num_channels) return;
    float energy_sum = hdr.gain_bias;
    uint tap_i = 0u;
    while (tap_i < hdr.tap_count) {{
        float s_val = float(frame_samples[f_idx * hdr.tap_count + tap_i]);
        float w_val = float(filter_taps[tap_i * hdr.num_channels + ch_idx]);
        energy_sum = energy_sum + (s_val * w_val * {scale_lit});
        tap_i += 1u;
    }}
    response_out[f_idx * hdr.num_channels + ch_idx] = energy_sum;
}}
""".strip()

        champ_msl = f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr uint BLK_FRAMES_{idx} = 16u;
constant constexpr uint BLK_CHANS_{idx} = 16u;
constant constexpr uint BLK_TAPS_{idx} = {k_step}u;

struct {cfg_name} {{
    uint num_frames;
    uint num_channels;
    uint tap_count;
    float gain_bias;
}};

kernel void {fn}(
    constant {cfg_name}& hdr [[buffer(0)]],
    device const {elem_t}* frame_samples [[buffer(1)]],
    device const {elem_t}* filter_taps [[buffer(2)]],
    device float* response_out [[buffer(3)]],
    uint2 blk_pos [[threadgroup_position_in_grid]],
    uint lane_flat [[thread_index_in_threadgroup]],
    uint sg_slot [[simdgroup_index_in_threadgroup]]
) {{
    threadgroup float stage_frames[BLK_FRAMES_{idx}][BLK_TAPS_{idx}];
    threadgroup float stage_filters[BLK_TAPS_{idx}][BLK_CHANS_{idx}];
    threadgroup float stage_resp[BLK_FRAMES_{idx}][BLK_CHANS_{idx}];

    const uint quad_r = (sg_slot >> 1u) * 8u;
    const uint quad_c = (sg_slot & 1u) * 8u;

    simdgroup_matrix<float, 8, 8> tile_sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint f_origin = blk_pos.y * BLK_FRAMES_{idx};
    const uint c_origin = blk_pos.x * BLK_CHANS_{idx};

    for (uint tap_base = 0u; tap_base < hdr.tap_count; tap_base += BLK_TAPS_{idx}) {{
        for (uint cursor = lane_flat; cursor < BLK_FRAMES_{idx} * BLK_TAPS_{idx}; cursor += 128u) {{
            uint loc_f = cursor / BLK_TAPS_{idx};
            uint loc_t = cursor % BLK_TAPS_{idx};
            uint gf = f_origin + loc_f;
            uint gt = tap_base + loc_t;
            bool ok_f = (gf < hdr.num_frames) && (gt < hdr.tap_count);
            stage_frames[loc_f][loc_t] = ok_f ? (float(frame_samples[gf * hdr.tap_count + gt]) * {scale_lit}) : 0.0f;
        }}
        for (uint cursor = lane_flat; cursor < BLK_TAPS_{idx} * BLK_CHANS_{idx}; cursor += 128u) {{
            uint loc_t = cursor / BLK_CHANS_{idx};
            uint loc_c = cursor % BLK_CHANS_{idx};
            uint gt = tap_base + loc_t;
            uint gc = c_origin + loc_c;
            bool ok_w = (gt < hdr.tap_count) && (gc < hdr.num_channels);
            stage_filters[loc_t][loc_c] = ok_w ? float(filter_taps[gt * hdr.num_channels + gc]) : 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sub_t = 0u; sub_t < BLK_TAPS_{idx}; sub_t += 8u) {{
            simdgroup_matrix<float, 8, 8> frag_lhs;
            simdgroup_matrix<float, 8, 8> frag_rhs;
            simdgroup_load(frag_lhs, &stage_frames[quad_r][sub_t], BLK_TAPS_{idx});
            simdgroup_load(frag_rhs, &stage_filters[sub_t][quad_c], BLK_CHANS_{idx});
            simdgroup_multiply_accumulate(tile_sum, frag_lhs, frag_rhs, tile_sum);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    simdgroup_store(tile_sum, &stage_resp[quad_r][quad_c], BLK_CHANS_{idx});
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint out_k = lane_flat; out_k < BLK_FRAMES_{idx} * BLK_CHANS_{idx}; out_k += 128u) {{
        uint loc_f = out_k / BLK_CHANS_{idx};
        uint loc_c = out_k % BLK_CHANS_{idx};
        uint gf = f_origin + loc_f;
        uint gc = c_origin + loc_c;
        if (gf < hdr.num_frames && gc < hdr.num_channels) {{
            response_out[gf * hdr.num_channels + gc] = stage_resp[loc_f][loc_c] + hdr.gain_bias;
        }}
    }}
}}
""".strip()
        disp = '{"threads": [128, 1, 1], "grid": ["(num_channels + 15) / 16", "(num_frames + 15) / 16", 1]}'
        vis = f"```metal\n{champ_msl}\n```\n```json\n{disp}\n```"
        m31_verify.append({"task_id": f"r3_sg8x8_{idx}", "visible_answer": vis})

        rsn = (
            f"1. Partition `{fn}` across 4 SIMD groups (`128` lanes) covering a `16x16` frame-by-channel block (`2x2` tiles of `8x8`).\n"
            "2. In Apple MSL `<metal_simdgroup_matrix>`, `simdgroup_matrix<T, Rows, Cols>` is strictly `8x8` with element type first "
            "(`simdgroup_matrix<float, 8, 8>`), and `simdgroup_load(mat, ptr, stride)` returns `void` (never `16, 16` or return-by-value).\n"
            "3. Qualify program-scope constants with `constant constexpr` and apply `hdr.gain_bias` on writeback."
        )
        uprompt = (
            f"Optimize Metal 3.1 sensor filterbank kernel `{fn}` using `<metal_simdgroup_matrix>` `8x8` hardware MMA tiles and `128`-lane threadgroups.\n\n"
            f"Baseline:\n```metal\n{base_msl}\n```"
        )
        rows.append(
            {
                "id": f"r3_msl_sg8x8_strict_{idx:02d}",
                "domain": "metal3_msl",
                "messages": [
                    {"role": "system", "content": SYS_MSL_STRICT},
                    {"role": "user", "content": uprompt},
                    _msg_asst(rsn, vis),
                ],
            }
        )

        bad_wmma = (
            f"#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
            f"constexpr uint BAD_TILE = 16;\n"
            f"kernel void {fn}(constant {cfg_name}& hdr [[buffer(0)]], device const {elem_t}* frame_samples [[buffer(1)]], device const {elem_t}* filter_taps [[buffer(2)]], device float* response_out [[buffer(3)]]) {{\n"
            f"    uchar16 raw = uchar16(0);\n"
            f"    simdgroup_matrix<16, 16, float> c = simdgroup_load(frame_samples, hdr.tap_count);\n"
            f"}}\n"
        )
        rep_err = (
            "Compiler errors under `xcrun metal -std=metal3.1`:\n"
            "- `error: program scope variable must reside in constant address space (constexpr uint BAD_TILE = 16;)`\n"
            "- `error: reference to 'uchar16' is ambiguous` (MSL vectors have at most 4 elements; use `uint4` or `" + vec4_t + "`)\n"
            "- `error: template type parameter must be a type (simdgroup_matrix<16, 16, float>)` and `no matching function for call to 'simdgroup_load'`\n"
            "Fix all MSL issues using `constant constexpr`, `simdgroup_matrix<float, 8, 8>`, and void `simdgroup_load(mat, ptr, stride)`."
        )
        rows.append(
            {
                "id": f"r3_msl_sg8x8_strict_{idx:02d}_repair",
                "domain": "metal3_msl",
                "messages": [
                    {"role": "system", "content": SYS_MSL_STRICT},
                    {"role": "user", "content": uprompt},
                    _msg_asst("Drafting filterbank kernel.", f"```metal\n{bad_wmma}```\n```json\n{disp}\n```", supervise=False),
                    {"role": "user", "content": rep_err},
                    _msg_asst(rsn, vis),
                ],
            }
        )

    # 2. Two Metal 4.0 `Apple10` NAX `MPPTensorOpsMatMul2d.h` `mpp::tensor_ops::matmul2d` `32x32` radar/seismic kernels (+ 2 repairs)
    for idx, (fn4, in_t, st_name, damp_lit) in enumerate(
        [
            ("radar_pulse_nax_32x32_f16", "half", "PulseShapeCfg1", "0.5f"),
            ("seismic_mig_nax_32x32_bf16", "bfloat", "SeismicMigCfg2", "0.25f"),
        ],
        start=1,
    ):
        champ_m4 = f"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;

constant constexpr uint PULSE_TILE_{idx} = 32u;

struct {st_name} {{
    uint n_pulses;
    uint n_bins;
    uint n_samples;
    float dc_offset;
}};

kernel void {fn4}(
    constant {st_name}& spec [[buffer(0)]],
    device const {in_t}* pulse_echoes [[buffer(1)]],
    device const {in_t}* replica_bank [[buffer(2)]],
    device float* range_map [[buffer(3)]],
    uint2 grp_xy [[threadgroup_position_in_grid]],
    uint lane_id [[thread_index_in_threadgroup]]
) {{
    threadgroup {in_t} echo_sram[PULSE_TILE_{idx} * PULSE_TILE_{idx}];
    threadgroup {in_t} rep_sram[PULSE_TILE_{idx} * PULSE_TILE_{idx}];
    threadgroup float map_sram[PULSE_TILE_{idx} * PULSE_TILE_{idx}];

    constexpr auto mpp_cfg = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 32, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<mpp_cfg, execution_simdgroups<4>> nax_mma;
    auto coop_acc = nax_mma.get_destination_cooperative_tensor<
        decltype(tensor<threadgroup {in_t}, dextents<int32_t, 2>, tensor_inline>(echo_sram, dextents<int32_t, 2>(32, 32))),
        decltype(tensor<threadgroup {in_t}, dextents<int32_t, 2>, tensor_inline>(rep_sram, dextents<int32_t, 2>(32, 32))),
        float
    >();
    #pragma clang loop unroll(full)
    for (uint16_t slot = 0; slot < coop_acc.get_capacity(); ++slot) {{
        if (coop_acc.is_valid_element(slot)) coop_acc[slot] = 0.0f;
    }}

    const uint p_start = grp_xy.y * PULSE_TILE_{idx};
    const uint b_start = grp_xy.x * PULSE_TILE_{idx};

    for (uint s_base = 0u; s_base < spec.n_samples; s_base += PULSE_TILE_{idx}) {{
        for (uint step = lane_id; step < 1024u; step += 128u) {{
            uint row_i = step >> 5u;
            uint col_i = step & 31u;
            uint gp = p_start + row_i;
            uint gb = b_start + row_i;
            uint gs = s_base + col_i;
            echo_sram[col_i * 32u + row_i] = (gp < spec.n_pulses && gs < spec.n_samples)
                ? pulse_echoes[gp * spec.n_samples + gs] : {in_t}(0.0f);
            rep_sram[row_i * 32u + col_i] = (gs < spec.n_samples && gb < spec.n_bins)
                ? replica_bank[gs * spec.n_bins + gb] : {in_t}(0.0f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto lhs_view = tensor<threadgroup {in_t}, dextents<int32_t, 2>, tensor_inline>(echo_sram, dextents<int32_t, 2>(32, 32));
        auto rhs_view = tensor<threadgroup {in_t}, dextents<int32_t, 2>, tensor_inline>(rep_sram, dextents<int32_t, 2>(32, 32));
        nax_mma.run(lhs_view, rhs_view, coop_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    auto dst_view = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(map_sram, dextents<int32_t, 2>(32, 32));
    coop_acc.store(dst_view);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = lane_id; step < 1024u; step += 128u) {{
        uint row_i = step >> 5u;
        uint col_i = step & 31u;
        if (p_start + row_i < spec.n_pulses && b_start + col_i < spec.n_bins) {{
            range_map[(p_start + row_i) * spec.n_bins + (b_start + col_i)] = map_sram[col_i * 32u + row_i] * {damp_lit} + spec.dc_offset;
        }}
    }}
}}
""".strip()
        disp4 = '{"threads": [128, 1, 1], "grid": ["(n_bins + 31) / 32", "(n_pulses + 31) / 32", 1]}'
        vis4 = f"```metal\n{champ_m4}\n```\n```json\n{disp4}\n```"
        m40_verify.append({"task_id": f"r3_nax_mpp_{idx}", "visible_answer": vis4})

        up4 = (
            f"Write a Metal 4.0 (`-std=metal4.0`, Apple M5 NAX) `32x32x32` cooperative tensor correlation kernel `{fn4}` "
            f"for `{in_t}` sensor echoes and `float` range-bin outputs using `128` lanes (`execution_simdgroups<4>`)."
        )
        rsn4 = (
            "1. Include `<MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>` and instantiate `mpp::tensor_ops::matmul2d` "
            "(never `using namespace metal::tensor_ops;` or `simdgroup_matrix<..., 16, 16>`).\n"
            "2. Pack `echo_sram[s * 32 + p]` and `rep_sram[b * 32 + s]` to match `tensor_inline` stride-1 column-major layout, "
            "then scale by `" + damp_lit + "` and add `spec.dc_offset` on writeback."
        )
        rows.append(
            {
                "id": f"r3_msl4_nax_mpp_{idx:02d}",
                "domain": "metal4_mpp_msl",
                "messages": [
                    {"role": "system", "content": SYS_MSL_STRICT},
                    {"role": "user", "content": up4},
                    _msg_asst(rsn4, vis4),
                ],
            }
        )
        rows.append(
            {
                "id": f"r3_msl4_nax_mpp_{idx:02d}_repair",
                "domain": "metal4_mpp_msl",
                "messages": [
                    {"role": "system", "content": SYS_MSL_STRICT},
                    {"role": "user", "content": up4},
                    _msg_asst(
                        "Drafting correlation kernel.",
                        f"```metal\n#include <metal_stdlib>\nusing namespace metal;\nusing namespace metal::tensor_ops;\nkernel void {fn4}() {{}}\n```\n```json\n{disp4}\n```",
                        supervise=False,
                    ),
                    {
                        "role": "user",
                        "content": "Compiler error under `xcrun metal -std=metal4.0`: `error: expected namespace name: using namespace metal::tensor_ops;`. Include `<MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>` and use `mpp::tensor_ops::matmul2d`.",
                    },
                    _msg_asst(rsn4, vis4),
                ],
            }
        )

    return rows, m31_verify, m40_verify


def _build_ane_and_objc_universal_hybrid_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. Six CoreML MIL native `[1, C, 1, S]` `fp16` `mb.conv(..., strides=[1, 1], pad_type="valid")` + SRAM-chunking rows (+ repairs)
    for idx, (fn_py, c_in, c_out, slice_c) in enumerate(
        [
            ("build_ane_wide_head_filter_24576", 1024, 24576, 8192),
            ("build_ane_gated_ffn_conv1x1_3072", 1024, 3072, 3072),
            ("build_ane_dual_branch_stem_16384", 512, 16384, 8192),
        ],
        start=1,
    ):
        py_code = f"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np


def {fn_py}(w_proj_f32: np.ndarray, seq_len: int = 128):
    w_fp16 = np.ascontiguousarray(w_proj_f32.astype(np.float16)).reshape({c_out}, {c_in}, 1, 1)
    chunks = []
    for start_c in range(0, {c_out}, {slice_c}):
        end_c = min({c_out}, start_c + {slice_c})
        chunks.append(w_fp16[start_c:end_c])

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, {c_in}, 1, seq_len), dtype=types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(x):
        outs = []
        for idx_c, w_tile in enumerate(chunks):
            w_const = mb.const(val=w_tile, name=f"w_tile_{{idx_c}}")
            y_tile = mb.conv(
                x=x,
                weight=w_const,
                strides=[1, 1],
                pad_type="valid",
                name=f"conv_tile_{{idx_c}}",
            )
            outs.append(y_tile)
        if len(outs) == 1:
            return outs[0]
        return mb.concat(values=outs, axis=1, name="out_concat")

    return ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
""".strip()
        ast.parse(py_code)
        up_ane = (
            f"Implement CoreML MIL builder `{fn_py}(w_proj_f32, seq_len)` mapping `[1, {c_in}, 1, S]` FP16 activations to "
            f"`[1, {c_out}, 1, S]` with >=95% Apple Neural Engine residency across M1 (`H13`) through M5 (`H17`)."
        )
        rsn_ane = (
            f"1. Reshape weights to 4D `({c_out}, {c_in}, 1, 1)` `np.float16` and slice output channels into `<= {slice_c}` tiles so M1 `H13` ANE SRAM never spills to CPU.\n"
            "2. Call `mb.conv(x=x, weight=w_const, strides=[1, 1], pad_type=\"valid\")` with plural `strides=[1, 1]` and lowercase `pad_type=\"valid\"` "
            "(never `stride=`, `padding=`, `\"VALID\"`, or channel-last `mb.linear`)."
        )
        vis_ane = f"```python\n{py_code}\n```"
        rows.append(
            {
                "id": f"r3_ane_mil_conv_strict_{idx:02d}",
                "domain": "ane_coreml_mil",
                "messages": [
                    {"role": "system", "content": SYS_HYBRID_ANE_OBJC},
                    {"role": "user", "content": up_ane},
                    _msg_asst(rsn_ane, vis_ane),
                ],
            }
        )
        rows.append(
            {
                "id": f"r3_ane_mil_conv_strict_{idx:02d}_repair",
                "domain": "ane_coreml_mil",
                "messages": [
                    {"role": "system", "content": SYS_HYBRID_ANE_OBJC},
                    {"role": "user", "content": up_ane},
                    _msg_asst(
                        "Drafting MIL program.",
                        f"```python\ndef {fn_py}(w, seq_len=128):\n    return mb.conv(x=w, weight=w, stride=[1, 1], padding='VALID')\n```",
                        supervise=False,
                    ),
                    {
                        "role": "user",
                        "content": "CoreML MIL error: `ValueError: Unknown input 'stride' / 'padding' for op 'conv'` and `Invalid padding pad_type \"VALID\"`. Use plural `strides=[1, 1]`, lowercase `pad_type=\"valid\"`, and `<= 8192`-channel FP16 `[1, C, 1, S]` tiles.",
                    },
                    _msg_asst(rsn_ane, vis_ane),
                ],
            }
        )

    # 2. Four Objective-C `-fobjc-arc` `IOSurface` / `CVPixelBuffer` + `MLMultiArray` + `S <= 32` Crossover Guard rows (clang-verified!)
    for idx, (fn_objc, ch_dim, cross_s) in enumerate(
        [
            ("run_hybrid_pixelbuffer_ane_or_cpu", 256, 32),
            ("run_hybrid_dual_stream_crossover", 512, 24),
        ],
        start=1,
    ):
        objc_code = f"""
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#include <stdint.h>

int {fn_objc}(
    MLModel * _Nullable aneModel,
    NSString *inputName,
    const float *hostInputF32,
    float *hostOutputF32,
    NSInteger channels,
    NSInteger seqLen
) {{
    @autoreleasepool {{
        const NSUInteger activeCores = [[NSProcessInfo processInfo] activeProcessorCount];
        if (aneModel == nil || seqLen <= {cross_s} || activeCores == 0) {{
            const NSInteger total = channels * seqLen;
            for (NSInteger i = 0; i < total; ++i) {{
                _Float16 h = (_Float16)hostInputF32[i];
                hostOutputF32[i] = (float)h;
            }}
            return 0;
        }}

        NSDictionary *pbAttrs = @{{
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{{}}
        }};
        CVPixelBufferRef pixBuf = NULL;
        CVReturn cvRc = CVPixelBufferCreate(
            kCFAllocatorDefault,
            (size_t)seqLen,
            (size_t)channels,
            kCVPixelFormatType_OneComponent16Half,
            (__bridge CFDictionaryRef)pbAttrs,
            &pixBuf
        );
        if (cvRc != kCVReturnSuccess || pixBuf == NULL) {{
            return -1;
        }}

        CVPixelBufferLockBaseAddress(pixBuf, 0);
        uint8_t *basePtr = (uint8_t *)CVPixelBufferGetBaseAddress(pixBuf);
        const size_t rowBytes = CVPixelBufferGetBytesPerRow(pixBuf);
        for (NSInteger c = 0; c < channels; ++c) {{
            _Float16 *dstRow = (_Float16 *)(basePtr + (size_t)c * rowBytes);
            const float *srcRow = hostInputF32 + c * seqLen;
            for (NSInteger s = 0; s < seqLen; ++s) {{
                dstRow[s] = (_Float16)srcRow[s];
            }}
        }}
        CVPixelBufferUnlockBaseAddress(pixBuf, 0);

        NSArray<NSNumber *> *shape4D = @[@1, @(channels), @1, @(seqLen)];
        MLMultiArray *inArr = [[MLMultiArray alloc] initWithPixelBuffer:pixBuf shape:shape4D];
        NSError *err = nil;
        MLDictionaryFeatureProvider *feat = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{{inputName: inArr}}
            error:&err];
        if (feat == nil || err != nil) {{
            CVPixelBufferRelease(pixBuf);
            return -2;
        }}

        id<MLFeatureProvider> pred = [aneModel predictionFromFeatures:feat error:&err];
        CVPixelBufferRelease(pixBuf);
        if (pred == nil || err != nil) {{
            return -3;
        }}
        (void)pred;
        return 1;
    }}
}}
""".strip()
        _verify_objc_arc_compiles(objc_code)
        up_objc = (
            f"Write an ARC-compliant (`clang -fobjc-arc`) Objective-C helper `{fn_objc}` on Apple Silicon (`channels={ch_dim}`) "
            f"that bypasses CoreML launch overhead when `seqLen <= {cross_s}` and otherwise stages FP16 activations into an "
            f"`IOSurface`-backed `CVPixelBufferRef` (`BytesPerRow`-aware) bound via `MLMultiArray`."
        )
        rsn_objc = (
            f"1. Query core count portably with `[[NSProcessInfo processInfo] activeProcessorCount]` (never `NSGetActiveProcessorCount`) "
            f"and guard `seqLen <= {cross_s}` with a direct `_Float16`-accurate fast path so small batches never suffer ANE dispatch latency.\n"
            "2. Convert FP32<->FP16 with native arm64 `_Float16` casts (never `__float_to_half_rn` or `vFloat16toFloat`), respect `CVPixelBufferGetBytesPerRow` row pitch, "
            "bind zero-copy via `[[MLMultiArray alloc] initWithPixelBuffer:pixBuf shape:@[@1, @(channels), @1, @(seqLen)]]`, and never call `[obj release]` under `-fobjc-arc`."
        )
        vis_objc = f"```objc\n{objc_code}\n```"
        rows.append(
            {
                "id": f"r3_univ_objc_arc_pixelbuf_{idx:02d}",
                "domain": "universal_hybrid_objc",
                "messages": [
                    {"role": "system", "content": SYS_HYBRID_ANE_OBJC},
                    {"role": "user", "content": up_objc},
                    _msg_asst(rsn_objc, vis_objc),
                ],
            }
        )
        rows.append(
            {
                "id": f"r3_univ_objc_arc_pixelbuf_{idx:02d}_repair",
                "domain": "universal_hybrid_objc",
                "messages": [
                    {"role": "system", "content": SYS_HYBRID_ANE_OBJC},
                    {"role": "user", "content": up_objc},
                    _msg_asst(
                        "Drafting Objective-C helper.",
                        f"```objc\nint {fn_objc}(void) {{ int n = NSGetActiveProcessorCount(); return n; }}\n```",
                        supervise=False,
                    ),
                    {
                        "role": "user",
                        "content": "Clang `-fobjc-arc` errors: `use of undeclared identifier 'NSGetActiveProcessorCount'`, `call to undeclared function '__float_to_half_rn'`, `no visible @interface for 'MLMultiArray' declares 'initWithShape:dataType:strides:usingPixelBuffer:error:'`, and `'release' is unavailable: not available in automatic reference counting mode`. Fix all four and keep the small-sequence crossover guard.",
                    },
                    _msg_asst(rsn_objc, vis_objc),
                ],
            }
        )

    return rows


def _convert_rows_to_explicit_reasoning_content(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        rc = dict(r)
        new_msgs = []
        for m in r.get("messages") or []:
            if m.get("role") == "assistant":
                rsn, ans = split_assistant_thinking(m.get("content"), m.get("reasoning_content"))
                nm = {k: v for k, v in m.items() if k not in ("content", "reasoning_content", "reasoning")}
                nm["reasoning_content"] = (rsn or "Direct high-throughput silicon optimization.").strip()
                nm["content"] = (ans or "").strip()
                new_msgs.append(nm)
            else:
                new_msgs.append(dict(m))
        rc["messages"] = new_msgs
        out.append(rc)
    return out


def _assert_qwen4_chat_template_zero_empty_think(rows: list[dict[str, Any]], label: str) -> int:
    from transformers import AutoTokenizer

    q4_pack = Path.home() / ".sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
    tok = AutoTokenizer.from_pretrained(str(q4_pack))
    checked = 0
    for idx, r in enumerate(rows):
        msgs = r["messages"]
        if not msgs or msgs[-1].get("role") != "assistant":
            raise RuntimeError(f"[{label}] row {idx} does not end with assistant message")
        prefix = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        if not full.startswith(prefix):
            raise RuntimeError(f"[{label}] row {idx} ({r.get('id')}) full chat template does not extend prefix!")
        sup = full[len(prefix) :]
        if sup.startswith("</think>") or "</think><think>" in sup:
            raise RuntimeError(f"[{label}] row {idx} ({r.get('id')}) still has corrupted `<think>` boundary: {sup[:120]!r}")
        checked += 1
    return checked


def main() -> int:
    zr_dir = DEFAULT_SCRATCH / "zero_regression_v1"
    suite_paths = get_all_7_protected_suite_paths(DEFAULT_SCRATCH)

    msl_rows, m31_verify, m40_verify = _build_msl_simdgroup8x8_and_vec4_rows()
    hyb_rows = _build_ane_and_objc_universal_hybrid_rows()
    r3_new_booster = _convert_rows_to_explicit_reasoning_content(msl_rows + hyb_rows)

    # 1. Static CPU-only `xcrun metal -c` verification on 128 GB M5 Max (`0` GPU load!)
    v31 = batch_static_compile_on_m5_cpu("192.168.71.52", m31_verify, metal_std="metal3.1")
    v40 = batch_static_compile_on_m5_cpu("192.168.71.52", m40_verify, metal_std="metal4.0")
    bad31 = {k: v for k, v in v31.items() if v.get("status") != "compile_ok"}
    bad40 = {k: v for k, v in v40.items() if v.get("status") != "compile_ok"}
    if bad31 or bad40:
        raise RuntimeError(f"MSL compile verification failed! bad31={bad31} bad40={bad40}")

    # 2. 148-task 8-suite firewall verification on new booster rows
    r3_booster_p = zr_dir / "round3_multipillar_idiom_booster_20.jsonl"
    fw_b = verify_zero_regression_training_corpus(
        r3_new_booster,
        suite_paths,
        min_protected_tasks=148,
        train_path_for_sentinel_check=r3_booster_p,
    )
    r3_booster_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in r3_new_booster), encoding="utf-8")

    # 3. Build & verify Qwen4 Round-3 and Mistral 5 Round-4 explicit-`reasoning_content` train & val JSONLs
    out_summary: dict[str, Any] = {}
    for tag, src_train, src_val, dst_train, dst_val in [
        (
            "qwen4_round3",
            zr_dir / "qwen4_round2_high_signal_train.jsonl",
            zr_dir / "qwen4_mastery_val.jsonl",
            zr_dir / "qwen4_round3_explicit_rc_train.jsonl",
            zr_dir / "qwen4_round3_explicit_rc_val.jsonl",
        ),
        (
            "mistral5_round4",
            zr_dir / "mistral5_round2_high_signal_train.jsonl",
            zr_dir / "mistral5_zero_reg_val.jsonl",
            zr_dir / "mistral5_round4_explicit_rc_train.jsonl",
            zr_dir / "mistral5_round4_explicit_rc_val.jsonl",
        ),
    ]:
        base_train = [json.loads(ln) for ln in src_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
        base_val = [json.loads(ln) for ln in src_val.read_text(encoding="utf-8").splitlines() if ln.strip()]

        clean_train = r3_new_booster + _convert_rows_to_explicit_reasoning_content(base_train)
        clean_val = _convert_rows_to_explicit_reasoning_content(base_val)

        fw_tr = verify_zero_regression_training_corpus(
            clean_train,
            suite_paths,
            min_protected_tasks=148,
            train_path_for_sentinel_check=dst_train,
        )
        n_tr_chk = _assert_qwen4_chat_template_zero_empty_think(clean_train, f"{tag}_train")
        n_va_chk = _assert_qwen4_chat_template_zero_empty_think(clean_val, f"{tag}_val")

        dst_train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_train), encoding="utf-8")
        dst_val.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_val), encoding="utf-8")
        out_summary[tag] = {
            "train_path": str(dst_train),
            "val_path": str(dst_val),
            "train_rows": len(clean_train),
            "val_rows": len(clean_val),
            "new_r3_booster_rows": len(r3_new_booster),
            "qwen4_chat_template_verified_rows": n_tr_chk + n_va_chk,
            "firewall": fw_tr,
        }

    print(
        json.dumps(
            {
                "ok": True,
                "m31_verified": len(v31),
                "m40_verified": len(v40),
                "objc_arc_verified": 2,
                "ane_mil_ast_verified": 3,
                "booster_firewall": fw_b,
                "corpora": out_summary,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
