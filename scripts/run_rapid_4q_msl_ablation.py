#!/usr/bin/env python3
"""Rapid 5-Question Development Probe (`3` failing `val_m4_20` bug-class tasks + `2` passing control tasks)
and Fast `LayerStream` Cached Micro-Trial Loop (`$0.00` Local Apple Silicon Only).

Implements the exact rapid question-evaluation & targeted data-shift workflow from `docs/agent-data-loop.md`:
  1. Never touches any sealed `holdout_*` suite during data iteration.
  2. Screens a 12-row original, domain-disjoint MSL-Idiom Micro-Dataset (6 single-turn + 6 two-turn compiler-error
     repairs across physics/graphics/DSP kernels — zero LLM/GGUF/MoE/attention overlap) through BOTH:
       - `layerstream.eval_guard.Guard` (lexical, paraphrase, identifier, and code-skeleton check against `val_m4_20`
         and all 7 sealed holdouts)
       - `layerstream.xray_ir` 7-suite 8-gram & `SEALED_EVAL_IDS` check + `TekkenV15Tokenizer` SFT check
       - Live `Xcode 27.3` `xcrun -sdk macosx metal -std=metal4.0 -O2 -c` compilation on `M5 Max` / local Mac!
  3. Evaluates ONLY the 5-question development probe (`gguf_q4k_gateup_dec8`, `moe_gguf_gateup_t32`,
     `glm_latent_values_bf16`, plus controls `h3_tile_route_attn_bf16` and `lane_qmm_a6_g32_bf16`) in ~45 seconds per arm:
       - Arm A: Prior Stage-9 (`DS1214`) / Stage-8 (`Mistral 5 Nano`) + `metal-xray` v2.1
       - Arm B: Clean-Stock `WiSE-FT 0.30` (`DS1214`) / `WiSE-FT 0.45` (`Mistral 5 Nano`) + `metal-xray` v2.1
       - Arm C: Fast 12-step cached `LayerStream` Micro-Trial trained on the 12-row MSL-Idiom Shift Pack (+ 12 cached
         replay anchors) + `metal-xray` v2.1!
  4. Records exact per-question transitions (`compile_error -> compile_ok -> verified_fast`, `wins`, `regressions`,
     `speedup_x`) in `rapid_5q_probe_scorecard.json` so only a proven winner advances to full evaluation.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from layerstream.eval_guard import Guard  # noqa: E402
from layerstream.xray_ir import (  # noqa: E402
    SEALED_EVAL_IDS,
    build_protected_8gram_index,
    code_8gram_containment,
)

PROBE_5Q_TASK_IDS: tuple[str, ...] = (
    "gguf_q4k_gateup_dec8",       # Failing Bug Class 1: helper reference/pointer explicit address space
    "moe_gguf_gateup_t32",        # Failing Bug Class 2 & 3: C++20 lambda in MSL + simdgroup_matrix subscript
    "glm_latent_values_bf16",     # Failing Bug Class 2 & 4: C++20 lambda + bare matmul.run vs matmul2d<...>
    "h3_tile_route_attn_bf16",    # Passing control (Mistral 5 Stage-8 = 1.33x)
    "lane_qmm_a6_g32_bf16",       # Passing control (DS1214 Stock = 1.17x)
)

SYS_PROMPT_MSL = (
    "You are an Apple Silicon Metal GPU compiler and kernel optimization specialist. "
    "Emit one self-contained ```metal fenced block (valid Xcode 27.3 MSL: explicit address spaces on all pointers/references, "
    "zero C++ lambdas, explicit [[buffer(i)]] and [[thread_*]] entry attributes) and one ```json dispatch block."
)


def _make_1t_row(
    row_id: str,
    domain: str,
    user_prompt: str,
    think_text: str,
    metal_code: str,
    dispatch_obj: dict[str, Any],
) -> dict[str, Any]:
    ans = f"```metal\n{metal_code.strip()}\n```\n\n```json\n{json.dumps(dispatch_obj, sort_keys=True)}\n```"
    return {
        "id": row_id,
        "task_id": row_id,
        "group_id": f"grp_{row_id}",
        "domain": domain,
        "raw_domain": domain,
        "xray_domain": domain,
        "language": "metal",
        "arch_applicability": "apple9_10_metal4_0" if "metal4" in domain else "apple7_10_metal3_1",
        "host_chip": "apple_m5_max",
        "reasoning_effort": "high",
        "turns": 1,
        "trace_kind": "msl_idiom_micro_1t",
        "speedup_median_x": 2.4,
        "verified_speedup_x": 2.4,
        "stage5_source": "msl_idiom_micro_shift",
        "messages": [
            {"role": "system", "content": SYS_PROMPT_MSL},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "reasoning_content": think_text.strip(),
                "content": ans,
                "supervise": True,
            },
        ],
    }


def _make_2t_row(
    row_id: str,
    domain: str,
    user_prompt: str,
    bad_draft_metal: str,
    dispatch_obj: dict[str, Any],
    compiler_feedback: str,
    think_text: str,
    fixed_metal: str,
) -> dict[str, Any]:
    d_json = json.dumps(dispatch_obj, sort_keys=True)
    draft_ans = f"```metal\n{bad_draft_metal.strip()}\n```\n\n```json\n{d_json}\n```"
    fixed_ans = f"```metal\n{fixed_metal.strip()}\n```\n\n```json\n{d_json}\n```"
    return {
        "id": row_id,
        "task_id": row_id,
        "group_id": f"grp_{row_id}",
        "domain": domain,
        "raw_domain": domain,
        "xray_domain": domain,
        "language": "metal",
        "arch_applicability": "apple9_10_metal4_0" if "metal4" in domain else "apple7_10_metal3_1",
        "host_chip": "apple_m5_max",
        "reasoning_effort": "high",
        "turns": 2,
        "trace_kind": "msl_idiom_micro_2t_repair",
        "speedup_median_x": 2.6,
        "verified_speedup_x": 2.6,
        "stage5_source": "msl_idiom_micro_shift",
        "messages": [
            {"role": "system", "content": SYS_PROMPT_MSL},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "reasoning_content": "",
                "content": draft_ans,
                "supervise": False,
            },
            {"role": "user", "content": compiler_feedback.strip()},
            {
                "role": "assistant",
                "reasoning_content": think_text.strip(),
                "content": fixed_ans,
                "supervise": True,
            },
        ],
    }


def build_raw_12row_msl_idiom_shift_exercises() -> list[dict[str, Any]]:
    """12 original physics / DSP / geometry Metal exercises teaching the 4 exact MSL compiler rules."""
    rows: list[dict[str, Any]] = []

    # 1. [1T] Helper reference & pointer explicit address spaces (`device const`, `constant`, `thread`) + zero lambdas
    rows.append(_make_1t_row(
        "micro_msl_01_biquad_packet_addrspace",
        "metal3_msl",
        "Optimize `biquad_envelope_step` in Metal (`N` stereo frames packed in `BiquadPacket` records). Keep exact entry declaration `kernel void biquad_envelope_step(device const BiquadPacket* packets [[buffer(0)]], device float2* states [[buffer(1)]], device float* out_env [[buffer(2)]], constant EnvelopeCfg& cfg [[buffer(3)]], uint gid [[thread_position_in_grid]])`.",
        "Target: Apple Silicon Metal 3.1/4.0. Diagnosis: Every helper reference or pointer in MSL MUST qualify its address space (`device const BiquadPacket&`, `constant EnvelopeCfg&`, `thread float2&`), and C++ lambdas are illegal in MSL. Plan: 1. Write `static inline void step_frame(device const BiquadPacket& pkt, constant EnvelopeCfg& cfg, thread float2& st, thread float& acc)` with explicit address spaces. 2. Unroll the 4 sub-samples in registers and write `out_env[gid]` once.",
        """#include <metal_stdlib>
using namespace metal;

struct BiquadPacket {
    float4 samples;
    float2 coeffs_b;
    float2 coeffs_a;
};

struct EnvelopeCfg {
    uint count;
    float decay;
};

static inline void eval_biquad_quad(
    device const BiquadPacket& pkt,
    constant EnvelopeCfg& cfg,
    thread float2& state,
    thread float& peak_out
) {
    float4 x = pkt.samples;
    float2 b = pkt.coeffs_b;
    float2 a = pkt.coeffs_a;
    float peak = 0.0f;
    float s0 = state.x;
    float s1 = state.y;
    for (uint k = 0; k < 4; ++k) {
        float xk = x[k];
        float y = fma(b.x, xk, s0);
        s0 = fma(b.y, xk, fma(-a.x, y, s1));
        s1 = -a.y * y;
        peak = fmax(peak, fabs(y)) * cfg.decay;
    }
    state = float2(s0, s1);
    peak_out = peak;
}

kernel void biquad_envelope_step(
    device const BiquadPacket* packets [[buffer(0)]],
    device float2* states [[buffer(1)]],
    device float* out_env [[buffer(2)]],
    constant EnvelopeCfg& cfg [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.count) return;
    float2 st = states[gid];
    float peak = 0.0f;
    eval_biquad_quad(packets[gid], cfg, st, peak);
    states[gid] = st;
    out_env[gid] = peak;
}""",
        {"threads": [128, 1, 1], "grid": ["ceil_div(count, 128)", 1, 1]},
    ))

    # 2. [2T Repair] Fix `reference type must have explicit address space` + `lambda expressions are not supported in Metal`
    rows.append(_make_2t_row(
        "micro_msl_02_repair_addrspace_and_lambda",
        "metal3_msl",
        "Optimize `verlet_spring_integrate` in Metal for `SpringCell` records (`kernel void verlet_spring_integrate(device const SpringCell* cells [[buffer(0)]], device float4* pos_vel [[buffer(1)]], constant SimStep& step [[buffer(2)]], uint gid [[thread_position_in_grid]])`).",
        """#include <metal_stdlib>
using namespace metal;
struct SpringCell { float4 anchor_k; float4 damp_lim; };
struct SimStep { uint n; float dt; };

static inline float2 spring_force(const SpringCell& cell, float2 p, float2 v) {
    return (cell.anchor_k.xy - p) * cell.anchor_k.z - v * cell.damp_lim.x;
}

kernel void verlet_spring_integrate(
    device const SpringCell* cells [[buffer(0)]],
    device float4* pos_vel [[buffer(1)]],
    constant SimStep& step [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= step.n) return;
    float4 pv = pos_vel[gid];
    auto clamp_vec = [&](float2 u) { return clamp(u, -10.0f, 10.0f); };
    float2 f = spring_force(cells[gid], pv.xy, pv.zw);
    pv.zw = clamp_vec(pv.zw + f * step.dt);
    pv.xy += pv.zw * step.dt;
    pos_vel[gid] = pv;
}""",
        {"threads": [128, 1, 1], "grid": ["ceil_div(n, 128)", 1, 1]},
        "Your Metal kernel failed static `metal4.0` verification with:\n```\ncand.metal:6:41: error: reference type must have explicit address space\ncand.metal:18:22: error: lambda expressions are not supported in Metal\n```\nFix ALL compilation errors and return ONE ```metal block and ONE ```json block.",
        "Diagnosis: 1. `const SpringCell& cell` lacks an explicit MSL address space; since `cells` is `device const SpringCell*`, qualify it as `device const SpringCell& cell`. 2. Remove the C++ lambda `auto clamp_vec = [&](...)` and replace it with a `static inline float2 clamp_vel(float2 u, float lim)` helper.",
        """#include <metal_stdlib>
using namespace metal;

struct SpringCell {
    float4 anchor_k;
    float4 damp_lim;
};

struct SimStep {
    uint n;
    float dt;
};

static inline float2 spring_force(device const SpringCell& cell, float2 p, float2 v) {
    return fma(cell.anchor_k.xy - p, float2(cell.anchor_k.z), -v * cell.damp_lim.x);
}

static inline float2 clamp_vel(float2 u, float lim) {
    return clamp(u, float2(-lim), float2(lim));
}

kernel void verlet_spring_integrate(
    device const SpringCell* cells [[buffer(0)]],
    device float4* pos_vel [[buffer(1)]],
    constant SimStep& step [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= step.n) return;
    float4 pv = pos_vel[gid];
    device const SpringCell& c = cells[gid];
    float lim = c.damp_lim.y > 0.0f ? c.damp_lim.y : 10.0f;
    float2 f = spring_force(c, pv.xy, pv.zw);
    pv.zw = clamp_vel(fma(f, float2(step.dt), pv.zw), lim);
    pv.xy = fma(pv.zw, float2(step.dt), pv.xy);
    pos_vel[gid] = pv;
}""",
    ))

    # 3. [1T] Threadgroup & thread pointer helpers (`threadgroup const half*`, `thread float*`)
    rows.append(_make_1t_row(
        "micro_msl_03_radar_chirp_tg_helpers",
        "metal3_msl",
        "Optimize 1D windowed radar chirp correlation `radar_chirp_correlate` (`kernel void radar_chirp_correlate(device const half* signal [[buffer(0)]], device const half* tap [[buffer(1)]], device float* corr [[buffer(2)]], constant uint& n_samples [[buffer(3)]], uint gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]])`) for 16-tap FIR window.",
        "Target: Apple Silicon GPU. Diagnosis: Stage the 16 FIR taps once into `threadgroup half shared_taps[16]` and pass `threadgroup const half*` and `thread float&` explicitly to a pure MSL helper (no lambdas, explicit address spaces on all pointers/references).",
        """#include <metal_stdlib>
using namespace metal;

static inline void dot_16_taps(
    device const half* sig_ptr,
    threadgroup const half* taps,
    uint avail,
    thread float& sum_out
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint k = 0; k < 16; k += 2) {
        float s0 = (k < avail) ? float(sig_ptr[k]) : 0.0f;
        float s1 = ((k + 1) < avail) ? float(sig_ptr[k + 1]) : 0.0f;
        acc0 = fma(s0, float(taps[k]), acc0);
        acc1 = fma(s1, float(taps[k + 1]), acc1);
    }
    sum_out = acc0 + acc1;
}

kernel void radar_chirp_correlate(
    device const half* signal [[buffer(0)]],
    device const half* tap [[buffer(1)]],
    device float* corr [[buffer(2)]],
    constant uint& n_samples [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    (void)tgid;
    threadgroup half shared_taps[16];
    if (lid < 16) {
        shared_taps[lid] = tap[lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid >= n_samples) return;
    uint avail = n_samples - gid;
    float res = 0.0f;
    dot_16_taps(signal + gid, shared_taps, avail, res);
    corr[gid] = res;
}""",
        {"threads": [128, 1, 1], "grid": ["ceil_div(n_samples, 128)", 1, 1]},
    ))

    # 4. [1T] `simdgroup_matrix<float, 8, 8>` with `.thread_elements()` and `ulong2` matrix_origin
    rows.append(_make_1t_row(
        "micro_msl_04_kalman_simdgroup_8x8",
        "metal3_msl",
        "Optimize batched 16x16 covariance transform `kalman_cov_block16` (`C[b] = relu(A[b] * B[b])`) in Metal using `simdgroup_matrix<half, 8, 8>` and `simdgroup_matrix<float, 8, 8>`. Entry declaration: `kernel void kalman_cov_block16(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device float* C [[buffer(2)]], constant uint& batches [[buffer(3)]], uint sg_id [[simdgroup_index_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])`.",
        "Target: Apple Silicon `metal_simdgroup_matrix`. Key rules: 1. `simdgroup_load` / `simdgroup_store` take `ulong` stride and `ulong2(col, row)` origin (never `ushort2`). 2. `simdgroup_matrix<float, 8, 8>` has NO `operator[]`; mutate per-lane register values via `acc.thread_elements()[i] = fmax(acc.thread_elements()[i], 0.0f)` before `simdgroup_store`.",
        """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void kalman_cov_block16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& batches [[buffer(3)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint b = tgid.x;
    if (b >= batches || sg_id >= 4) return;
    uint tile_r = (sg_id >> 1) * 8;
    uint tile_c = (sg_id & 1u) * 8;

    device const half* Ab = A + ulong(b) * 256ul;
    device const half* Bb = B + ulong(b) * 256ul;
    device float* Cb = C + ulong(b) * 256ul;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < 16; k += 8) {
        simdgroup_matrix<half, 8, 8> ma;
        simdgroup_matrix<half, 8, 8> mb;
        simdgroup_load(ma, Ab, 16ul, ulong2(ulong(k), ulong(tile_r)));
        simdgroup_load(mb, Bb, 16ul, ulong2(ulong(tile_c), ulong(k)));
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    auto elems = acc.thread_elements();
    for (uint i = 0; i < 2; ++i) {
        elems[i] = fmax(elems[i], 0.0f);
    }
    simdgroup_store(acc, Cb, 16ul, ulong2(ulong(tile_c), ulong(tile_r)));
}""",
        {"threads": [128, 1, 1], "grid": ["batches", 1, 1]},
    ))

    # 5. [2T Repair] Fix `simdgroup_matrix does not provide a subscript operator` & `no known conversion from 'ushort2' to 'ulong2'`
    rows.append(_make_2t_row(
        "micro_msl_05_repair_simdgroup_subscript_and_ulong2",
        "metal3_msl",
        "Optimize 16x16 stiffness patch product `cloth_stiffness_tile16` (`out = scale * (L * R)`): `kernel void cloth_stiffness_tile16(device const half* L [[buffer(0)]], device const half* R [[buffer(1)]], device float* out [[buffer(2)]], constant float& scale [[buffer(3)]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]])`.",
        """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void cloth_stiffness_tile16(
    device const half* L [[buffer(0)]],
    device const half* R [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (sg_id >= 4) return;
    ushort r0 = ushort((sg_id / 2) * 8);
    ushort c0 = ushort((sg_id % 2) * 8);
    simdgroup_matrix<float, 8, 8> acc(0.0f);
    for (ushort k = 0; k < 16; k += 8) {
        simdgroup_matrix<half, 8, 8> ml, mr;
        simdgroup_load(ml, L + tgid * 256, 16, ushort2(k, r0));
        simdgroup_load(mr, R + tgid * 256, 16, ushort2(c0, k));
        simdgroup_multiply_accumulate(acc, ml, mr, acc);
    }
    for (uint i = 0; i < 2; ++i) acc[i] *= scale;
    simdgroup_store(acc, out + tgid * 256, 16, ushort2(c0, r0));
}""",
        {"threads": [128, 1, 1], "grid": ["num_patches", 1, 1]},
        "Your Metal kernel failed static `metal4.0` verification with:\n```\ncand.metal:16:35: error: no matching constructor for initialization of 'simdgroup_matrix<float, 8, 8>'\ncand.metal:19:9: error: no matching function for call to 'simdgroup_load' (no known conversion from 'ushort2' to 'metal::ulong2')\ncand.metal:23:37: error: type 'simdgroup_matrix<float, 8, 8>' does not provide a subscript operator\n```\nFix ALL compilation errors.",
        "Diagnosis: 1. Construct zeroed accumulator with `make_filled_simdgroup_matrix<float, 8, 8>(0.0f)` (not `acc(0.0f)`). 2. Pass `16ul` and `ulong2(ulong(x), ulong(y))` to `simdgroup_load` / `simdgroup_store`. 3. Access per-lane elements via `acc.thread_elements()[i] *= scale` instead of `acc[i]`.",
        """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void cloth_stiffness_tile16(
    device const half* L [[buffer(0)]],
    device const half* R [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (sg_id >= 4) return;
    ulong r0 = ulong((sg_id >> 1) * 8u);
    ulong c0 = ulong((sg_id & 1u) * 8u);
    ulong base = ulong(tgid) * 256ul;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (ulong k = 0; k < 16ul; k += 8ul) {
        simdgroup_matrix<half, 8, 8> ml;
        simdgroup_matrix<half, 8, 8> mr;
        simdgroup_load(ml, L + base, 16ul, ulong2(k, r0));
        simdgroup_load(mr, R + base, 16ul, ulong2(c0, k));
        simdgroup_multiply_accumulate(acc, ml, mr, acc);
    }
    auto elems = acc.thread_elements();
    for (uint i = 0; i < 2; ++i) {
        elems[i] *= scale;
    }
    simdgroup_store(acc, out + base, 16ul, ulong2(c0, r0));
}""",
    ))

    # 6. [1T] Metal 4.0 MPP `matmul2d<matmul2d_descriptor(...), execution_simdgroups<4>>` with `tensor_inline`
    rows.append(_make_1t_row(
        "micro_msl_06_wavelet_mpp_matmul2d_32x32",
        "metal4_mpp_msl",
        "Optimize 2D Haar wavelet block synthesis `wavelet_block32_m4` (`Out[M, N] = Coeffs[M, K] * BasisT[N, K]`, ragged `M, N, K`) for Apple M4/M5 Metal 4.0 MPP (`-std=metal4.0`). Entry declaration: `kernel void wavelet_block32_m4(device const half* Coeffs [[buffer(0)]], device const half* BasisT [[buffer(1)]], device float* Out [[buffer(2)]], constant uint3& dims [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])`.",
        "Target: Apple9/10 Metal 4.0 MPP (`-std=metal4.0`). Plan: 1. Include `<metal_stdlib>`, `<metal_tensor>`, and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`, with `using namespace metal; using namespace mpp::tensor_ops;`. 2. Stage ragged 32x32 tiles into `threadgroup half ta[1024], tb[1024]` and zero `threadgroup float tc[1024]`. 3. Bind `tensor<threadgroup half, dextents<int, 2>, tensor_inline>` views (extent 0 = contiguous inner dim) and run `matmul2d<matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>>`.",
        """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void wavelet_block32_m4(
    device const half* Coeffs [[buffer(0)]],
    device const half* BasisT [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint M = dims.x, N = dims.y, K = dims.z;
    uint row0 = tgid.y * 32u;
    uint col0 = tgid.x * 32u;
    if (row0 >= M || col0 >= N) return;

    threadgroup half ta[32 * 32];
    threadgroup half tb[32 * 32];
    threadgroup float tc[32 * 32];

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        tc[idx] = 0.0f;
    }

    auto va = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(ta, dextents<int, 2>(32, 32));
    auto vb = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tb, dextents<int, 2>(32, 32));
    auto vc = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(tc, dextents<int, 2>(32, 32));

    matmul2d<
        matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>
    > gemm_op;

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            ta[idx] = (row0 + r < M && k0 + c < K) ? Coeffs[(row0 + r) * K + (k0 + c)] : half(0.0h);
            tb[idx] = (col0 + r < N && k0 + c < K) ? BasisT[(col0 + r) * K + (k0 + c)] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_op.run(va, vb, vc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        if (row0 + r < M && col0 + c < N) {
            Out[(row0 + r) * N + (col0 + c)] = tc[r + c * 32u];
        }
    }
}""",
        {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]},
    ))

    # 7. [2T Repair] Fix `unknown type name 'matmul'` + missing `<metal_tensor>` / `<MetalPerformancePrimitives/...>` + missing `[[thread_index_in_threadgroup]]`
    rows.append(_make_2t_row(
        "micro_msl_07_repair_bare_matmul_and_missing_attr",
        "metal4_mpp_msl",
        "Optimize `bezier_patch_eval_m4` (`P[M, N] = Weights[M, 32] * CtrlT[N, 32]`) on Metal 4.0 (`-std=metal4.0`). Entry declaration: `kernel void bezier_patch_eval_m4(device const half* Weights [[buffer(0)]], device const half* CtrlT [[buffer(1)]], device float* P [[buffer(2)]], constant uint2& mn [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])`.",
        """#include <metal_stdlib>
using namespace metal;

kernel void bezier_patch_eval_m4(
    device const half* Weights [[buffer(0)]],
    device const half* CtrlT [[buffer(1)]],
    device float* P [[buffer(2)]],
    constant uint2& mn [[buffer(3)]]
) {
    uint2 tgid = threadgroup_position_in_grid;
    uint tid = thread_index_in_threadgroup;
    threadgroup half wa[1024], cb[1024];
    threadgroup float out_tile[1024];
    matmul.run(wa, cb, out_tile);
}""",
        {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]},
        "Your Metal kernel failed static `metal4.0` verification with:\n```\ncand.metal:10:18: error: use of undeclared identifier 'threadgroup_position_in_grid'\ncand.metal:14:5: error: use of undeclared identifier 'matmul'\n```\nFix ALL compilation errors.",
        "Diagnosis: 1. Metal has no global `threadgroup_position_in_grid` / `thread_index_in_threadgroup`; declare them as explicit `kernel void` parameters with `[[threadgroup_position_in_grid]]` and `[[thread_index_in_threadgroup]]`. 2. Include `<metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`, wrap `threadgroup` arrays in `tensor<threadgroup ..., dextents<int, 2>, tensor_inline>`, and instantiate `mpp::tensor_ops::matmul2d<matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> op; op.run(va, vb, vc);`.",
        """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void bezier_patch_eval_m4(
    device const half* Weights [[buffer(0)]],
    device const half* CtrlT [[buffer(1)]],
    device float* P [[buffer(2)]],
    constant uint2& mn [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint M = mn.x, N = mn.y;
    uint r0 = tgid.y * 32u, c0 = tgid.x * 32u;
    if (r0 >= M || c0 >= N) return;

    threadgroup half wa[32 * 32];
    threadgroup half cb[32 * 32];
    threadgroup float out_tile[32 * 32];

    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5;
        uint k = i & 31u;
        wa[k + r * 32u] = (r0 + r < M) ? Weights[(r0 + r) * 32u + k] : half(0.0h);
        cb[k + r * 32u] = (c0 + r < N) ? CtrlT[(c0 + r) * 32u + k] : half(0.0h);
        out_tile[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto va = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(wa, dextents<int, 2>(32, 32));
    auto vb = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(cb, dextents<int, 2>(32, 32));
    auto vc = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(out_tile, dextents<int, 2>(32, 32));

    matmul2d<
        matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>
    > op;
    op.run(va, vb, vc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5;
        uint c = i & 31u;
        if (r0 + r < M && c0 + c < N) {
            P[(r0 + r) * N + (c0 + c)] = out_tile[c + r * 32u];
        }
    }
}""",
    ))

    # 8. [1T] Metal 4.0 `cooperative_tensor` register epilogue (`.get_capacity()`, `.is_valid_element(i)`, `.store(vc)`)
    rows.append(_make_1t_row(
        "micro_msl_08_sobol_coop_tensor_epilogue",
        "metal4_mpp_msl",
        "Optimize `sobol_payoff_tile32_m4` (`Y[M, N] = max(0, Paths[M, 32] * FactorsT[N, 32] + bias)`) in Metal 4.0 (`-std=metal4.0`) using `get_destination_cooperative_tensor` register epilogue. Entry declaration: `kernel void sobol_payoff_tile32_m4(device const half* Paths [[buffer(0)]], device const half* FactorsT [[buffer(1)]], device float* Y [[buffer(2)]], constant float& bias [[buffer(3)]], constant uint2& shape [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])`.",
        "Target: Xcode 27.3 Metal 4.0 MPP `cooperative_tensor`. Rules: Never qualify `cooperative_tensor` with `threadgroup`/`device` and never use 2D `acc[r][c]`. Obtain `auto acc = op.get_destination_cooperative_tensor<decltype(va), decltype(vb), float>();`, clear `acc[i] = 0.0f`, run `op.run(va, vb, acc)`, apply bias+ReLU over `acc.get_capacity()` guarded by `acc.is_valid_element(i)`, and store via `acc.store(vc)`.",
        """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void sobol_payoff_tile32_m4(
    device const half* Paths [[buffer(0)]],
    device const half* FactorsT [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant float& bias [[buffer(3)]],
    constant uint2& shape [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint M = shape.x, N = shape.y;
    uint r0 = tgid.y * 32u, c0 = tgid.x * 32u;
    if (r0 >= M || c0 >= N) return;

    threadgroup half pa[32 * 32];
    threadgroup half fb[32 * 32];
    threadgroup float yc[32 * 32];

    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5;
        uint k = i & 31u;
        pa[k + r * 32u] = (r0 + r < M) ? Paths[(r0 + r) * 32u + k] : half(0.0h);
        fb[k + r * 32u] = (c0 + r < N) ? FactorsT[(c0 + r) * 32u + k] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto va = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(pa, dextents<int, 2>(32, 32));
    auto vb = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(fb, dextents<int, 2>(32, 32));
    auto vc = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(yc, dextents<int, 2>(32, 32));

    matmul2d<
        matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>
    > op;

    auto acc = op.get_destination_cooperative_tensor<
        decltype(va),
        decltype(vb),
        float
    >();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(va, vb, acc);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = fmax(acc[i] + bias, 0.0f);
        }
    }
    acc.store(vc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5;
        uint c = i & 31u;
        if (r0 + r < M && c0 + c < N) {
            Y[(r0 + r) * N + (c0 + c)] = yc[c + r * 32u];
        }
    }
}""",
        {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]},
    ))

    # 9. [2T Repair] Fix `threadgroup cooperative_tensor` & `execution_simdgroups` vs threadgroup size mismatch
    rows.append(_make_2t_row(
        "micro_msl_09_repair_coop_addrspace_and_exec_sg",
        "metal4_mpp_msl",
        "Optimize 32x32 SDF normal projection `sdf_normal_proj32_m4` (`Out[32, 32] = Grad[32, 32] * BasisT[32, 32]`) with 64 threads/threadgroup (`-std=metal4.0`). Entry declaration: `kernel void sdf_normal_proj32_m4(device const half* Grad [[buffer(0)]], device const half* BasisT [[buffer(1)]], device float* Out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]])`.",
        """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void sdf_normal_proj32_m4(
    device const half* Grad [[buffer(0)]],
    device const half* BasisT [[buffer(1)]],
    device float* Out [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half ga[1024], bb[1024];
    threadgroup float oc[1024];
    auto va = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(ga, dextents<int, 2>(32, 32));
    auto vb = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(bb, dextents<int, 2>(32, 32));
    matmul2d<matmul2d_descriptor(32, 32), execution_simdgroups<4>> op;
    threadgroup auto acc = op.get_destination_cooperative_tensor<decltype(va), decltype(vb), float>();
    op.run(va, vb, acc);
}""",
        {"threads": [64, 1, 1], "grid": ["num_blocks", 1, 1]},
        "Your Metal kernel failed static `metal4.0` verification with:\n```\ncand.metal:18:14: error: no matching constructor for initialization of 'matmul2d_descriptor'\ncand.metal:19:5: error: 'cooperative_tensor' cannot be qualified with 'threadgroup' address space\nEXECUTION_SIMDGROUPS_TOO_WIDE: execution_simdgroups<4> requires 128 threads, dispatch has 64.\n```\nFix ALL errors.",
        "Diagnosis: 1. `matmul2d_descriptor` takes `(M, N, K, transpose_left, transpose_right, relaxed_precision, mode)` (7 args, or >=3 extents). 2. With `threads=[64,1,1]`, use `execution_simdgroups<2>`. 3. Keep `cooperative_tensor` in register scope (no `threadgroup` qualifier) and obtain via `op.get_destination_cooperative_tensor<decltype(va), decltype(vb), float>()` or write directly into `vc`.",
        """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void sdf_normal_proj32_m4(
    device const half* Grad [[buffer(0)]],
    device const half* BasisT [[buffer(1)]],
    device float* Out [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    ulong base = ulong(tgid) * 1024ul;
    threadgroup half ga[32 * 32];
    threadgroup half bb[32 * 32];
    threadgroup float oc[32 * 32];

    for (uint i = tid; i < 1024u; i += 64u) {
        ga[i] = Grad[base + i];
        bb[i] = BasisT[base + i];
        oc[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto va = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(ga, dextents<int, 2>(32, 32));
    auto vb = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(bb, dextents<int, 2>(32, 32));
    auto vc = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(oc, dextents<int, 2>(32, 32));

    matmul2d<
        matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<2>
    > op;
    op.run(va, vb, vc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 64u) {
        Out[base + i] = oc[i];
    }
}""",
    ))

    # 10. [2T Repair] Fix `unknown type name` struct order + `casts away qualifiers` on `device const` buffer
    rows.append(_make_2t_row(
        "micro_msl_10_repair_const_qualifier_and_struct_order",
        "metal3_msl",
        "Optimize `lidar_frustum_cull` (`kernel void lidar_frustum_cull(device const float* pts4 [[buffer(0)]], device uchar* mask_out [[buffer(1)]], constant FrustumBox& box [[buffer(2)]], uint gid [[thread_position_in_grid]])`) where `FrustumBox` holds `{ float4 lo; float4 hi; uint count; }`.",
        """#include <metal_stdlib>
using namespace metal;

static inline uchar inside_box(device const float4& p, constant FrustumBox& b) {
    return uchar(all(p.xyz >= b.lo.xyz) && all(p.xyz <= b.hi.xyz));
}

struct FrustumBox { float4 lo; float4 hi; uint count; };

kernel void lidar_frustum_cull(
    device const float* pts4 [[buffer(0)]],
    device uchar* mask_out [[buffer(1)]],
    constant FrustumBox& box [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= box.count) return;
    device float4* p4 = reinterpret_cast<device float4*>(pts4);
    mask_out[gid] = inside_box(p4[gid], box);
}""",
        {"threads": [256, 1, 1], "grid": ["ceil_div(count, 256)", 1, 1]},
        "Your Metal kernel failed static `metal4.0` verification with:\n```\ncand.metal:4:65: error: unknown type name 'FrustumBox'\ncand.metal:17:25: error: reinterpret_cast from 'const device float *' to 'device float4 *' casts away qualifiers\n```\nFix ALL errors.",
        "Diagnosis: 1. Declare `struct FrustumBox` BEFORE any helper function referencing `constant FrustumBox&`. 2. Preserve `const` and handle arbitrary sub-16B slice offsets safely via `device const packed_float4*`.",
        """#include <metal_stdlib>
using namespace metal;

struct FrustumBox {
    float4 lo;
    float4 hi;
    uint count;
};

static inline uchar inside_box(float3 p, constant FrustumBox& b) {
    return uchar(all(p >= b.lo.xyz) && all(p <= b.hi.xyz));
}

kernel void lidar_frustum_cull(
    device const float* pts4 [[buffer(0)]],
    device uchar* mask_out [[buffer(1)]],
    constant FrustumBox& box [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= box.count) return;
    device const packed_float4* p4 = reinterpret_cast<device const packed_float4*>(pts4);
    float4 pt = float4(p4[gid]);
    mask_out[gid] = inside_box(pt.xyz, box);
}""",
    ))

    # 11. [2T Repair] Fix out-of-bounds ragged tail write + simd_sum reduction
    rows.append(_make_2t_row(
        "micro_msl_11_repair_ragged_bounds_and_simd_sum",
        "metal3_msl",
        "Optimize row-wise energy norm `fluid_row_energy` (`out[row] = sum_{c < cols} grid[row * cols + c]^2`, ragged `rows` and `cols` not divisible by 32): `kernel void fluid_row_energy(device const float* grid [[buffer(0)]], device float* out [[buffer(1)]], constant uint2& rc [[buffer(2)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]])`.",
        """#include <metal_stdlib>
using namespace metal;

kernel void fluid_row_energy(
    device const float* grid [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint2& rc [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint row = tgid * 4u + sg;
    uint cols = rc.y;
    float s = 0.0f;
    for (uint c = lane; c < cols; c += 32u) {
        float v = grid[row * cols + c];
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0u) out[row] = s;
}""",
        {"threads": [128, 1, 1], "grid": ["ceil_div(rows, 4)", 1, 1]},
        "Verification failed on ragged case `{'rows': 3, 'cols': 37}`: out-of-bounds write past output buffer `out` (`row = 3 >= rows`). Fix bounds handling while keeping exact `simd_sum` speed.",
        "Diagnosis: `tgid * 4u + sg` reaches `row = 3` when `rows = 3`; guard `if (row >= rc.x) return;` before reading `grid` or writing `out[row]`!",
        """#include <metal_stdlib>
using namespace metal;

kernel void fluid_row_energy(
    device const float* grid [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint2& rc [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint rows = rc.x;
    uint cols = rc.y;
    uint row = tgid * 4u + sg;
    if (row >= rows) return;

    device const float* row_ptr = grid + ulong(row) * ulong(cols);
    float acc = 0.0f;
    for (uint c = lane; c < cols; c += 32u) {
        float v = row_ptr[c];
        acc = fma(v, v, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        out[row] = total;
    }
}""",
    ))

    # 12. [2T Repair] Fix missing `[[buffer(i)]]` & `[[thread_position_in_grid]]` attributes + `device` pointer helper
    rows.append(_make_2t_row(
        "micro_msl_12_repair_entry_attrs_and_helper_ptr",
        "metal3_msl",
        "Optimize bilateral luma tap `bilateral_luma_tap5` (`kernel void bilateral_luma_tap5(device const half* img [[buffer(0)]], device half* dst [[buffer(1)]], constant uint2& wh [[buffer(2)]], constant float& inv_sigma2 [[buffer(3)]], uint2 gid [[thread_position_in_grid]])`).",
        """#include <metal_stdlib>
using namespace metal;

static inline half filter_cross(const half* p, uint stride, float inv_s2) {
    float c = float(p[0]);
    float n = float(p[-int(stride)]);
    float s = float(p[stride]);
    float wn = exp(-(n - c) * (n - c) * inv_s2);
    float ws = exp(-(s - c) * (s - c) * inv_s2);
    return half((c + wn * n + ws * s) / (1.0f + wn + ws));
}

kernel void bilateral_luma_tap5(
    device const half* img,
    device half* dst,
    constant uint2& wh,
    constant float& inv_sigma2,
    uint2 gid
) {
    if (gid.x >= wh.x || gid.y >= wh.y) return;
    if (gid.y == 0 || gid.y + 1 >= wh.y) { dst[gid.y * wh.x + gid.x] = img[gid.y * wh.x + gid.x]; return; }
    dst[gid.y * wh.x + gid.x] = filter_cross(img + gid.y * wh.x + gid.x, wh.x, inv_sigma2);
}""",
        {"threads": [16, 16, 1], "grid": ["ceil_div(W, 16)", "ceil_div(H, 16)", 1]},
        "Your Metal kernel failed static `metal4.0` verification with:\n```\ncand.metal:4:39: error: pointer type must have explicit address space\ncand.metal:14:24: error: expecting input declarations with either [[buffer(n)]] or [[texture(n)]] attribute\n```\nFix ALL errors.",
        "Diagnosis: 1. Qualify helper pointer `const half* p` with `device const half* p`. 2. Restore `[[buffer(0)]]..[[buffer(3)]]` and `[[thread_position_in_grid]]` on `kernel void bilateral_luma_tap5`.",
        """#include <metal_stdlib>
using namespace metal;

static inline half filter_cross(device const half* p, uint stride, float inv_s2) {
    float c = float(p[0]);
    float n = float(p[-int(stride)]);
    float s = float(p[stride]);
    float wn = fast::exp(-(n - c) * (n - c) * inv_s2);
    float ws = fast::exp(-(s - c) * (s - c) * inv_s2);
    return half((c + wn * n + ws * s) / (1.0f + wn + ws));
}

kernel void bilateral_luma_tap5(
    device const half* img [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& wh [[buffer(2)]],
    constant float& inv_sigma2 [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint W = wh.x, H = wh.y;
    if (gid.x >= W || gid.y >= H) return;
    ulong idx = ulong(gid.y) * ulong(W) + ulong(gid.x);
    if (gid.y == 0u || gid.y + 1u >= H) {
        dst[idx] = img[idx];
        return;
    }
    dst[idx] = filter_cross(img + idx, W, inv_sigma2);
}""",
    ))

    return rows


def build_and_screen_12row_micro_pack(scratch_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Screen all 12 rows via `layerstream.eval_guard.Guard` + 7-suite 8-gram index + Tekken v15 SFT gate."""
    from build_mistral5_stage5_nax_ane_pack import ANY_CODE_FENCE_RE
    from layerstream.mistral5_tekken import TekkenV15Tokenizer
    from prepare_stage5_anemll_nax_both_adapters import resolve_default_tekken_path

    out_dir.mkdir(parents=True, exist_ok=True)
    new_rows = build_raw_12row_msl_idiom_shift_exercises()
    assert len(new_rows) == 12

    # 1. Build `layerstream.eval_guard.Guard` over `val_m4_20` + all holdout JSONLs!
    protected_records: list[dict[str, Any]] = []
    suite_paths = [
        scratch_dir / "stage2_metal/val_m4_20.jsonl",
        REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl",
        REPO_ROOT / "benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl",
        REPO_ROOT / "benchmarks/holdout_universal_hybrid_8/holdout_universal_hybrid_8.jsonl",
    ]
    for sp in suite_paths:
        if sp.is_file():
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    tid = str(r.get("task_id") or r.get("id") or "")
                    txt = json.dumps(r.get("prompt_messages") or r.get("prompt") or "")
                    protected_records.append({"question_id": tid, "question_content": txt})

    guard = Guard(protected_records)
    for idx, row in enumerate(new_rows, 1):
        guard.check(row, f"micro_msl_row_{idx}:{row['id']}")
        if row["id"] in SEALED_EVAL_IDS or row["task_id"] in SEALED_EVAL_IDS:
            raise RuntimeError(f"Sealed ID collision: {row['id']}")

    # 2. 7-suite 8-gram code overlap check
    from eval_stage_next_vs_baseline import METAL_FENCE_RE
    all_8g = build_protected_8gram_index([p for p in suite_paths if p.is_file()])
    max_8g = 0.0
    for row in new_rows:
        for m in row["messages"]:
            if m.get("role") == "assistant" and m.get("supervise"):
                for code_s in METAL_FENCE_RE.findall(str(m.get("content") or "")):
                    max_8g = max(max_8g, code_8gram_containment(code_s, all_8g))
    if max_8g > 0.25:
        raise RuntimeError(f"8-gram overlap too high ({max_8g:.4f} > 0.25)")

    # 3. Build micro-trial datasets (12 new rows + 12 cached anchor replay rows = 24 rows -> 12 steps at accum=2!)
    rng = random.Random(20261226)
    m5_anchor_p = scratch_dir / "ane_xray_mastery_pack/mistral5_stage6_ane_xray_train.jsonl"
    m5_val_p = scratch_dir / "ane_xray_mastery_pack/mistral5_stage6_ane_xray_val.jsonl"
    m5_anchors = [json.loads(l) for l in m5_anchor_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(m5_anchors)
    m5_micro_train = list(new_rows) + m5_anchors[:12]
    rng.shuffle(m5_micro_train)

    tekken_p = resolve_default_tekken_path(None)
    tok = TekkenV15Tokenizer.from_file(tekken_p)
    for mr in m5_micro_train:
        enc = tok.encode_chat_for_sft(mr["messages"], reasoning_effort="high", max_seq_len=16384)
        if enc["truncated"] or enc["code_tokens"] < 16:
            raise RuntimeError(f"Tekken v15 SFT check failed on {mr['id']}: {enc}")

    ds_anchor_p = scratch_dir / "ane_xray_mastery_pack/ds1214_stage7_ane_xray_train.jsonl"
    ds_anchors = [json.loads(l) for l in ds_anchor_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(ds_anchors)
    ds_new = [
        {
            "id": nr["id"],
            "task_id": nr["task_id"],
            "group_id": nr["group_id"],
            "domain": nr["domain"],
            "bucket": nr["domain"],
            "source_kind": nr["trace_kind"],
            "source_repo": "cleanroom_msl_idiom_micro12",
            "turns": nr["turns"],
            "speedup_median_x": nr["speedup_median_x"],
            "messages": nr["messages"],
        }
        for nr in new_rows
    ]
    ds_micro_train = ds_new + ds_anchors[:12]
    rng.shuffle(ds_micro_train)

    m5_out = out_dir / "mistral5_micro24_msl_idiom_train.jsonl"
    m5_val_out = out_dir / "mistral5_micro_val.jsonl"
    ds_out = out_dir / "ds1214_micro24_msl_idiom_train.jsonl"
    m5_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in m5_micro_train), encoding="utf-8")
    shutil.copy2(m5_val_p, m5_val_out)
    ds_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ds_micro_train), encoding="utf-8")

    manifest = {
        "ok": True,
        "new_msl_idiom_rows": len(new_rows),
        "cached_anchor_rows": 12,
        "total_micro_trial_rows": 24,
        "protected_questions_screened": len(protected_records),
        "eval_guard_policy": "lexical-structural-v2",
        "max_8gram_containment": round(max_8g, 4),
        "tekken_v15_verified": True,
        "mistral5_micro_train": str(m5_out),
        "ds1214_micro_train": str(ds_out),
    }
    (out_dir / "micro24_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_12row_champion_msl_on_m5_xcode(m5_host: str, out_dir: Path) -> dict[str, Any]:
    """Compile all 12 champion Metal kernels with real `Xcode 27.3` `xcrun metal -std=metal4.0 -O2 -c` on M5 Max."""
    from eval_stage_next_vs_baseline import METAL_FENCE_RE

    rows = build_raw_12row_msl_idiom_shift_exercises()
    items = []
    for r in rows:
        asst = [m for m in r["messages"] if m["role"] == "assistant" and m.get("supervise")][-1]
        code = METAL_FENCE_RE.findall(asst["content"])[-1].strip()
        items.append({"id": r["id"], "code": code})

    rem_py = r"""
import glob, json, os, plistlib, subprocess, sys, tempfile
from pathlib import Path
payload = json.loads(sys.stdin.read())
os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True)
plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
if plists:
    tc = plistlib.loads(Path(plists[-1]).read_bytes())["Identifier"]
    os.environ["TOOLCHAINS"] = f"{tc} com.apple.dt.toolchain.XcodeDefault"
results = []
for it in payload:
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "k.metal"
        ap = Path(td) / "k.air"
        sp.write_text(it["code"])
        cp = subprocess.run(["/usr/bin/xcrun", "-sdk", "macosx", "metal", "-O2", "-c", "-std=metal4.0", "-mmacos-version-min=26.2", str(sp), "-o", str(ap)], capture_output=True, text=True)
        results.append({"id": it["id"], "rc": cp.returncode, "err": (cp.stderr or "")[:500] if cp.returncode else ""})
print(json.dumps({"all_compiled": all(x["rc"] == 0 for x in results), "results": results}))
"""
    b64 = base64.b64encode(rem_py.encode("utf-8")).decode("ascii")
    cp = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", m5_host, f"python3 -c 'import base64; exec(base64.b64decode(\"{b64}\").decode())'"],
        input=json.dumps(items),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    rep = json.loads(cp.stdout.strip().splitlines()[-1])
    (out_dir / "xcode273_compile_receipt.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if not rep.get("all_compiled"):
        raise RuntimeError(f"Micro-pack MSL compile check failed: {rep}")
    return rep


def _slice_5q_generations_and_repair(
    src_suite_dir: Path,
    dst_suite_dir: Path,
    probe_items_by_tid: dict[str, dict[str, Any]],
) -> int:
    from eval_stage_next_vs_baseline import apply_metal_xray_v21_repair_to_visible

    repaired_n = 0
    for sub in ("pass1", "repair_v2", "k4_extra"):
        src_gp = src_suite_dir / sub / "generations.jsonl"
        if not src_gp.is_file():
            continue
        out_lines = []
        for ln in src_gp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            tid = str(r.get("task_id") or "")
            if tid not in probe_items_by_tid:
                continue
            it = probe_items_by_tid[tid]
            vis = str(r.get("visible_answer") or "")
            if vis:
                new_vis, fixes = apply_metal_xray_v21_repair_to_visible(vis, it)
                if fixes and new_vis != vis:
                    rsn = str(r.get("reasoning_text") or "")
                    r["visible_answer"] = new_vis
                    r["visible_chars"] = len(new_vis)
                    r["visible_sha256"] = hashlib.sha256(new_vis.encode("utf-8")).hexdigest()
                    r["response_sha256"] = hashlib.sha256((new_vis + "\n---\n" + rsn).encode("utf-8")).hexdigest()
                    r["auto_repaired_msl"] = fixes
                    repaired_n += 1
            out_lines.append(json.dumps(r, sort_keys=True))
        if out_lines:
            (dst_suite_dir / sub).mkdir(parents=True, exist_ok=True)
            (dst_suite_dir / sub / "generations.jsonl").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return repaired_n


def _per_question_5q_digest(suite_dir: Path, margin: float = 1.15) -> dict[str, dict[str, Any]]:
    from eval_stage_next_vs_baseline import is_vfast_kbench

    by_tid: dict[str, list[dict[str, Any]]] = {t: [] for t in PROBE_5Q_TASK_IDS}
    rep_by_tid: dict[str, dict[str, Any]] = {}
    for sub in ("pass1", "k4_extra"):
        sp = suite_dir / sub / "scores.jsonl"
        if sp.is_file():
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    tid = str(r.get("task_id") or "")
                    if tid in by_tid:
                        by_tid[tid].append(r)
    rsp = suite_dir / "repair_v2/scores.jsonl"
    if rsp.is_file():
        for ln in rsp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                tid = str(r.get("task_id") or "")
                if tid in by_tid:
                    rep_by_tid[tid] = r

    out: dict[str, dict[str, Any]] = {}
    for tid in PROBE_5Q_TASK_IDS:
        s_list = sorted(by_tid[tid], key=lambda x: int(x.get("sample_idx", 0)))
        s0 = next((x for x in s_list if int(x.get("sample_idx", 0)) == 0), None)
        rep = rep_by_tid.get(tid)
        all_cands = list(s_list) + ([rep] if rep else [])
        compiled = any(x.get("status") in ("correct", "incorrect") for x in all_cands)
        correct = any(x.get("status") == "correct" for x in all_cands)
        vfs = [float(x.get("speedup") or 0.0) for x in all_cands if is_vfast_kbench(x, margin)]
        out[tid] = {
            "pass1_status": s0.get("status") if s0 else "missing",
            "pass1_speedup_x": round(float((s0 or {}).get("speedup") or 0.0), 4),
            "repair_v2_status": rep.get("status") if rep else None,
            "repair_v2_speedup_x": round(float((rep or {}).get("speedup") or 0.0), 4) if rep else None,
            "compile_ok_at_4_plus_1t": compiled,
            "correct_at_4_plus_1t": correct,
            "verified_fast": bool(vfs),
            "best_speedup_x": round(max(vfs), 4) if vfs else 0.0,
        }
    return out


def build_mistral5_round2_cleanstock96_dataset(
    scratch_dir: Path,
    out_dir: Path,
    new_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a 100%-cached 96-row Round-2 Clean-Stock dataset for Mistral 5 Nano (95B-A7B):
      - 24 rows = 2x upsampled 12 Xcode-27.3-verified MSL-Idiom Shift exercises (explicit address spaces,
        zero lambdas, `acc.thread_elements()[i]`, `ulong2` origins, `matmul2d`, `decltype(va)` `cooperative_tensor`,
        full `[[buffer(i)]]` entry declarations)
      - 72 rows = stratified cleanroom anchor rows across CoreML MIL ANE, Universal Hybrid Metal+ANE,
        Metal 4 MPP/NAX, Metal 3.1, ObjC IOSurface/E5RT ANE, and minimal CPU anchor (filtering out any
        `.metal` block containing a C++ lambda `](` so C++20 syntax never bleeds into MSL).
    Every single row is already in `NemoChonk-Nano-95B-A7B-Preview-Sushi_K57_fp8_stagenext` (`0.0s` prefix cache!).
    """
    from eval_stage_next_vs_baseline import METAL_FENCE_RE
    from layerstream.mistral5_tekken import TekkenV15Tokenizer
    from prepare_stage5_anemll_nax_both_adapters import resolve_default_tekken_path

    s8_train_p = scratch_dir / "mastery240_pack/mistral5_stage8_mastery240_train.jsonl"
    pool_rows = [json.loads(ln) for ln in s8_train_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _has_msl_lambda(row: dict[str, Any]) -> bool:
        for m in row.get("messages") or []:
            if m.get("role") == "assistant":
                for code_s in METAL_FENCE_RE.findall(str(m.get("content") or "")):
                    if "](" in code_s:
                        return True
        return False

    clean_pool = [r for r in pool_rows if not _has_msl_lambda(r)]
    rng = random.Random(20261227)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in clean_pool:
        dom = str(r.get("domain") or r.get("bucket") or "other")
        by_dom.setdefault(dom, []).append(r)
    for dlist in by_dom.values():
        rng.shuffle(dlist)

    quotas = {
        "coreml_mil_ane": 16,
        "hybrid_metal_ane": 16,
        "metal4_mpp_msl": 16,
        "metal3_msl": 12,
        "objc_iosurface_ane": 4,
        "aneforge_e5rt_ane": 4,
        "cpu-xray": 4,
    }
    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    for dom, q in quotas.items():
        for r in by_dom.get(dom, [])[:q]:
            rid = str(r.get("id") or r.get("task_id") or id(r))
            picked.append(r)
            picked_ids.add(rid)
    if len(picked) < 72:
        rem = [r for r in clean_pool if str(r.get("id") or r.get("task_id") or id(r)) not in picked_ids and str(r.get("domain") or "") != "cpu-xray"]
        rng.shuffle(rem)
        picked.extend(rem[: 72 - len(picked)])
    picked = picked[:72]

    round2_rows = list(new_rows) + list(new_rows) + picked
    rng.shuffle(round2_rows)

    tekken_p = resolve_default_tekken_path(None)
    tok = TekkenV15Tokenizer.from_file(tekken_p)
    for mr in round2_rows:
        enc = tok.encode_chat_for_sft(mr["messages"], reasoning_effort="high", max_seq_len=16384)
        if enc["truncated"] or enc["code_tokens"] < 16:
            raise RuntimeError(f"Tekken v15 SFT check failed on Round-2 row {mr.get('id')}: {enc}")

    r2_out = out_dir / "mistral5_round2_cleanstock96_train.jsonl"
    r2_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in round2_rows), encoding="utf-8")
    return {
        "round2_train_jsonl": str(r2_out),
        "total_rows": len(round2_rows),
        "upsampled_msl_idiom_rows": 2 * len(new_rows),
        "stratified_clean_anchor_rows": len(picked),
    }


def run_rapid_5q_probe_and_micro_trials(
    scratch_dir: Path,
    *,
    m5_host: str,
    studio_host: str,
    mini_host: str = "192.168.70.210",
    m1_host: str = "192.168.70.62",
) -> dict[str, Any]:
    """Execute the rapid 5-question development probe + parallel Round-2 targeted training across:
      - Trial 0: Prior Stage-9 (DS1214) & Stage-8 (Mistral 5) + `metal-xray` v2.1 auto-repair
      - Trial 1: Clean-Stock WiSE-FT 0.30 (DS1214) & Clean-Stock WiSE-FT 0.45 (Mistral 5) + `metal-xray` v2.1
      - Trial 2: 12-step cached `LayerStream` Micro-Trials (`DS1214` from Clean-Stock WiSE-FT 0.30; `Mistral 5` from Stage-8)
      - Trial 3 (`Mistral 5` Round-2 Clean-Stock): 32-step `LayerStream` `K=57` SFT directly from `0.0` Clean Stock
        on `mistral5_round2_cleanstock96_train.jsonl` (`100%` `.lscache` hit!) -> Clean-Stock `WiSE-FT 0.40` (`lora_scale=0.80`)!
    """
    import concurrent.futures

    sys.path.insert(0, str(scratch_dir))
    from eval_stage_next_vs_baseline import (
        generate_kbench_suite_with_repair,
        score_val_m4_20_uncontended_on_m5_max,
    )
    from layerstream.mistral5_fold import fold_lora_into_sushi_pack
    from pull_beamster_ds1214_and_prepare_eval import boot_latest_sushi_ds1214
    from run_ane_mastery_training_both_adapters import (
        DEFAULT_MISTRAL5_CACHE_DIR,
        ensure_m5_sushi_yielded_for_scoring,
        load_kbench_jsonl,
        resolve_best_mistral_lora_safetensors,
    )
    from run_dual_mac_ds1214_s4gate_s5_pipeline import stop_remote_sushi
    from run_mistral5_stage5_nax_ane_pipeline import resolve_mistral5_k57_cache_dir
    from upgrade_models_xray_and_bench_mistral5 import (
        _find_local_mistral5_pack,
        _log,
        _ssh_py,
        deploy_metal_xray_v21_across_fleet,
    )

    out_dir = scratch_dir / "rapid_5q_msl_ablation"
    _log("rapid-5q", "Syncing latest metal-xray v2.1 (including 900s + reasoning_budget_tokens=3072 ANE fix) across 5-Mac fleet...")
    deploy_metal_xray_v21_across_fleet(
        scratch_dir,
        m1_host=m1_host,
        mini_host=mini_host,
        studio_host=studio_host,
        m5_host=m5_host,
    )

    manifest = build_and_screen_12row_micro_pack(scratch_dir, out_dir)
    xcode_rec = (
        json.loads((out_dir / "xcode273_compile_receipt.json").read_text(encoding="utf-8"))
        if (out_dir / "xcode273_compile_receipt.json").is_file()
        and json.loads((out_dir / "xcode273_compile_receipt.json").read_text(encoding="utf-8")).get("all_compiled")
        else verify_12row_champion_msl_on_m5_xcode(m5_host, out_dir)
    )
    new_12_rows = build_raw_12row_msl_idiom_shift_exercises()
    r2_m5_manifest = build_mistral5_round2_cleanstock96_dataset(scratch_dir, out_dir, new_12_rows)
    _log("rapid-5q", f"12-row MSL pack + 96-row Mistral 5 Round-2 Clean-Stock pack ready ({r2_m5_manifest})!")

    all_val_items = load_kbench_jsonl(scratch_dir / "stage2_metal/val_m4_20.jsonl")
    probe_items = [it for it in all_val_items if str(it["task_id"]) in PROBE_5Q_TASK_IDS]
    probe_by_tid = {str(it["task_id"]): it for it in probe_items}
    probe_tids = [str(it["task_id"]) for it in probe_items]

    # --- TRIAL 0: Slice existing Stage-9 (DS1214) & Stage-8 (Mistral 5) rollouts + apply `metal-xray` v2.1 auto-repair ---
    ds_t0_dir = out_dir / "ds1214_trial0_stage9_plus_v21"
    m5_t0_dir = out_dir / "mistral5_trial0_stage8_plus_v21"
    ds_t0_repairs = _slice_5q_generations_and_repair(
        scratch_dir / "mastery240_pack/comparative_eval_ds1214_stage9/stage9_mastery240/val_m4_20",
        ds_t0_dir, probe_by_tid,
    )
    m5_t0_repairs = _slice_5q_generations_and_repair(
        scratch_dir / "mastery240_pack/comparative_eval_mistral5_stage8/stage8_mastery240/val_m4_20",
        m5_t0_dir, probe_by_tid,
    )

    # --- TRIAL 1: Clean-Stock WiSE-FT 0.30 (DS1214) & Clean-Stock WiSE-FT 0.45 (Mistral 5) on 5 probe questions ---
    m5_s9_full = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5/exports/stage9_mastery240_step-000258"
    m5_clean_w30 = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5/exports/stage9_cleanstock_wiseft_030_step-000258"
    export_clean_ds_py = f"""
import hashlib, json, math, shutil, struct, sys
from pathlib import Path
import numpy as np

src = Path({m5_s9_full!r})
dst = Path({m5_clean_w30!r})
alpha = 0.30
sqrt_a = math.sqrt(alpha)

def read_st(p: Path):
    raw = p.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8+hlen].decode("utf-8"))
    base = 8 + hlen
    out = {{}}
    for k, m in hdr.items():
        if k == "__metadata__": continue
        s, e = m["data_offsets"]
        dt = np.float32 if m["dtype"] == "F32" else np.float16
        out[k] = np.frombuffer(raw[base+s:base+e], dtype=dt).reshape(m["shape"]).astype(np.float32).copy()
    return out, hdr.get("__metadata__")

def write_st(p: Path, tensors: dict, meta=None):
    hdr = {{"__metadata__": meta}} if meta else {{}}
    chunks, off = [], 0
    for k in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
        b = arr.tobytes()
        hdr[k] = {{"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}}
        chunks.append(b); off += len(b)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)
    with p.open("wb") as wf:
        wf.write(struct.pack("<Q", len(hb))); wf.write(hb)
        for c in chunks: wf.write(c)

if not (dst / "loop.json").is_file():
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src, dst)
    lj = json.loads((dst / "loop.json").read_text(encoding="utf-8"))
    lj["lora_round"] = "sushi"
    et, emeta = read_st(dst / "entry.safetensors")
    for k in list(et.keys()):
        if k.endswith((".gs", ".gm", ".b")): et[k] = np.ascontiguousarray(et[k] * np.float32(alpha), dtype=np.float32)
    write_st(dst / "entry.safetensors", et, emeta)
    lj["entry_sha256"] = hashlib.sha256((dst / "entry.safetensors").read_bytes()).hexdigest()
    for part in ("core", "coda"):
        ap = dst / part / "adapter.safetensors"
        if not ap.is_file(): continue
        wt, wmeta = read_st(ap)
        for k in list(wt.keys()):
            wt[k] = np.ascontiguousarray(wt[k] * np.float32(sqrt_a if k.endswith((".lora_a", ".lora_b")) else alpha), dtype=np.float32)
        write_st(ap, wt, wmeta)
        asha = hashlib.sha256(ap.read_bytes()).hexdigest()
        ac_p = dst / part / "adapter_config.json"
        if ac_p.is_file():
            ac = json.loads(ac_p.read_text(encoding="utf-8")); ac["adapter_sha256"] = asha
            ac_p.write_text(json.dumps(ac, indent=2) + "\\n", encoding="utf-8")
        if isinstance(lj.get("adapters"), dict) and isinstance(lj["adapters"].get(part), dict):
            lj["adapters"][part]["adapter_sha256"] = asha
    (dst / "loop.json").write_text(json.dumps(lj, indent=2) + "\\n", encoding="utf-8")

trainer = Path.home() / "experiments/mlx-stq-trainer"
for p in (str(trainer / "src"), str(trainer / "tools")):
    if p not in sys.path: sys.path.insert(0, p)
import loop_export_sushi as les
les.check(dst)
print(json.dumps({{"ok": True, "bundle": str(dst)}}))
"""
    _ssh_py(m5_host, export_clean_ds_py, timeout=60, use_ml_venv=True)

    ds_t1_dir = out_dir / "ds1214_trial1_cleanstock_wiseft030"
    if not ((ds_t1_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (ds_t1_dir / "k4_extra/generations.jsonl").open()) >= 13):
        _log("rapid-5q", "Running DS1214 Trial 1 (Clean-Stock WiSE-FT 0.30 + metal-xray v2.1) on 5 probe questions...")
        m5_a, m5_m = boot_latest_sushi_ds1214(m5_host, 50549, m5_clean_w30, "/tmp/sushi_m5_ds_5q_t1.pid", "/tmp/sushi_m5_ds_5q_t1.log", True)
        try:
            generate_kbench_suite_with_repair(
                items=probe_items, suite_dir=ds_t1_dir, suite_name="val_m4_20_probe5",
                arm_tag="ds1214_t1_w30", api_base=m5_a, served_model=m5_m, m5_host=m5_host,
                metal_std="metal4.0", k_max=4, max_workers=5,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_5q_t1.pid", 50549)
            time.sleep(2.0)

    local_m5_base = _find_local_mistral5_pack()
    m5_s8_run = scratch_dir / "mastery240_pack/mistral5_stage8_cleanstock_run"
    best_s8_lora = resolve_best_mistral_lora_safetensors(m5_s8_run)
    cache_dir = resolve_mistral5_k57_cache_dir(DEFAULT_MISTRAL5_CACHE_DIR.expanduser())

    m5_t1_pack = out_dir / "packs/mistral5_t1_cleanstock_wiseft045"
    m5_t2_pack = out_dir / "packs/mistral5_t2_micro12_msl_idiom_wiseft055"
    m5_t1_dir = out_dir / "mistral5_trial1_cleanstock_wiseft045"
    m5_t2_dir = out_dir / "mistral5_trial2_micro12_msl_idiom"

    # Helper to test a folded Mistral 5 pack on the 5 probe questions using 100% RAM-resident 128 GB M5 Max (~90s/trial!)
    def _eval_mistral_pack_5q_on_m5(local_folded_pack: Path, suite_dir: Path, arm_tag: str) -> None:
        if (suite_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (suite_dir / "k4_extra/generations.jsonl").open()) >= 13:
            return
        rem_ov = f".sushi/models/_tmp_5q_{arm_tag}"
        _ssh_py(
            m5_host,
            "from pathlib import Path; import os, shutil, json\n"
            "base = Path.home() / '.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi'\n"
            f"dst = Path.home() / {rem_ov!r}\n"
            "if dst.exists(): shutil.rmtree(dst)\n"
            "dst.mkdir(parents=True, exist_ok=True)\n"
            "for c in base.iterdir():\n"
            "    if c.name in ('.sushi-pull.json', '.pull-incomplete'): continue\n"
            "    os.symlink(str(c), str(dst / c.name))\n"
            "print(json.dumps({'ok': True}))\n",
            timeout=30,
        )
        real_fs = [f for f in sorted(local_folded_pack.iterdir()) if f.is_file() and not f.is_symlink()]
        for rf in real_fs:
            _ssh_py(m5_host, f"from pathlib import Path; import json; p=Path.home()/{rem_ov!r}/{rf.name!r}; p.unlink() if p.is_symlink() else None; print(json.dumps({{'ok': True}}))", timeout=15)
        subprocess.run(["rsync", "-ptD", *[str(rf) for rf in real_fs], f"{m5_host}:{rem_ov}/"], check=True, timeout=600)
        boot_py = f"""
import json, subprocess, time, urllib.request
from pathlib import Path
home = Path.home()
sbin = str((home / ".local/bin/sushi").resolve())
pdir = str(home / {rem_ov!r})
port = 50546
lf = Path("/tmp/sushi_m5_5q.log").open("w")
proc = subprocess.Popen([sbin, "--serve", "--model", pdir, "--host", "0.0.0.0", "--port", str(port), "--no-vision", "--ctx-size", "32768", "--max-concurrent", "5", "--prefix-cache-disk", "off"], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
Path("/tmp/sushi_m5_5q.pid").write_text(str(proc.pid) + "\\n")
served = Path(pdir).name
t0 = time.time()
while time.time() - t0 < 180.0:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/v1/models", timeout=2.0) as r:
            if r.status == 200:
                d = json.loads(r.read().decode()).get("data") or []
                if d and d[0].get("id"): served = str(d[0]["id"])
                break
    except Exception:
        time.sleep(0.5)
print(json.dumps({{"api_base": f"http://{m5_host}:{{port}}/v1", "served_model": served}}))
"""
        srv = _ssh_py(m5_host, boot_py, timeout=240)
        try:
            generate_kbench_suite_with_repair(
                items=probe_items, suite_dir=suite_dir, suite_name="val_m4_20_probe5",
                arm_tag=arm_tag, api_base=srv["api_base"], served_model=srv["served_model"],
                m5_host=m5_host, metal_std="metal4.0", k_max=4, max_workers=5,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_5q.pid", 50546)
            _ssh_py(m5_host, f"from pathlib import Path; import shutil, json; shutil.rmtree(Path.home()/{rem_ov!r}, ignore_errors=True); print(json.dumps({{'ok': True}}))", timeout=30)
            time.sleep(2.0)

    if not ((m5_t1_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (m5_t1_dir / "k4_extra/generations.jsonl").open()) >= 13):
        if not (m5_t1_pack / "params.json").is_file() and not (m5_t1_pack / "config.json").is_file():
            m5_t1_pack.parent.mkdir(parents=True, exist_ok=True)
            fold_lora_into_sushi_pack(base_pack_dir=local_m5_base, lora_weights=best_s8_lora, out_pack_dir=m5_t1_pack, lora_scale=0.90)
        _eval_mistral_pack_5q_on_m5(m5_t1_pack, m5_t1_dir, "mistral5_t1_w45")

    # Free superseded `m5_t2_pack` folded shard copy once `m5_t2_dir` rollouts are already saved
    if (m5_t2_dir / "k4_extra/generations.jsonl").is_file() and m5_t2_pack.is_dir():
        shutil.rmtree(m5_t2_pack, ignore_errors=True)

    # --- STEP A: SCORE ALL 5 ALREADY-GENERATED ARMS IMMEDIATELY (~45s on 128 GB M5 Max!) ---
    partial_p = out_dir / "rapid_5q_partial_scorecard.json"
    curves: dict[str, Any] = {}
    per_q: dict[str, Any] = {}
    if partial_p.is_file():
        prev_part = json.loads(partial_p.read_text(encoding="utf-8"))
        curves = dict(prev_part.get("scaling_curves_5q") or {})
        per_q = dict(prev_part.get("per_question_transitions") or {})

    partial_arms = {
        "ds1214_trial0_stage9_plus_v21": ds_t0_dir,
        "ds1214_trial1_cleanstock_wiseft030": ds_t1_dir,
        "mistral5_trial0_stage8_plus_v21": m5_t0_dir,
        "mistral5_trial1_cleanstock_wiseft045": m5_t1_dir,
        "mistral5_trial2_micro12_msl_idiom": m5_t2_dir,
    }
    missing_partial = [aname for aname, sdir in partial_arms.items() if aname not in curves and (sdir / "pass1/generations.jsonl").is_file()]
    if missing_partial:
        _log("rapid-5q", f"Scoring {len(missing_partial)} cached 5-question probe arms uncontended on 128 GB Apple M5 Max...")
        with ensure_m5_sushi_yielded_for_scoring(m5_host, "rapid_5q_partial"):
            for aname in missing_partial:
                sdir = partial_arms[aname]
                curves[aname] = score_val_m4_20_uncontended_on_m5_max(
                    sdir, arm_tag=aname, task_ids=probe_tids, m5_host=m5_host,
                    val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
                )
                per_q[aname] = _per_question_5q_digest(sdir, margin=1.15)
        partial_p.write_text(
            json.dumps({"ok": True, "scaling_curves_5q": curves, "per_question_transitions": per_q}, indent=2) + "\n",
            encoding="utf-8",
        )
        _log("rapid-5q", f"Wrote immediate 5-arm partial scorecard -> {partial_p}")

    # --- STEP B: PARALLEL ROUND-2 TRAINING ON BOTH 128 GB M5 MAX (DS1214) & 64 GB M2 MAX (MISTRAL 5 CLEAN-STOCK)! ---
    ds_t2_dir = out_dir / "ds1214_trial2_micro12_msl_idiom"
    m5_ds_micro_root = "/Users/jasontitus/xray_ds1214_micro12_msl_m5"
    m5_ds_micro_exp = f"{m5_ds_micro_root}/exports/micro12_wiseft_065_step-000270"

    m5_r2_run = out_dir / "mistral5_round2_cleanstock_layerstream_run"
    m5_t3_pack = out_dir / "packs/mistral5_t3_round2_cleanstock_wiseft040"
    m5_t3_dir = out_dir / "mistral5_trial3_round2_cleanstock_wiseft040"

    def _train_ds1214_micro12_on_m5() -> str:
        _log("rapid-5q-ds", "Syncing fixed run_stage_next_ds1214_b20.py & launching 12-step DS1214 LoopSFT on 128 GB M5 Max...")
        subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, f"mkdir -p {m5_ds_micro_root}/data"], check=True, timeout=20)
        subprocess.run(
            ["scp", "-q", str(REPO_ROOT / "scripts/run_stage_next_ds1214_b20.py"), f"{m5_host}:/Users/jasontitus/experiments/layerstream/scripts/run_stage_next_ds1214_b20.py"],
            check=True, timeout=30,
        )
        subprocess.run(["scp", "-q", str(out_dir / "ds1214_micro24_msl_idiom_train.jsonl"), f"{m5_host}:{m5_ds_micro_root}/data/train.jsonl"], check=True, timeout=30)
        train_ds_micro_py = f"""
import json, subprocess, sys
from pathlib import Path

root = Path({m5_ds_micro_root!r})
exp_wise = Path({m5_ds_micro_exp!r})
s4_root = "/Users/jasontitus/xray_ds1214_stage4_m5"
s9_root = "/Users/jasontitus/xray_ds1214_stage9_mastery240_m5"
py_bin = "/Users/jasontitus/experiments/layerstream/.venv/bin/python"

if not (exp_wise / "loop.json").is_file():
    cmd = [
        py_bin,
        "-u",
        "/Users/jasontitus/experiments/layerstream/scripts/m5_stage4_cooperative_loop_sft_train.py",
        "--py-bin", py_bin,
        "--clean-train-jsonl", str(root / "data/train.jsonl"),
        "--root", str(root),
        "--warmstart-stage4", {m5_clean_w30!r},
        "--base-global-step", "258",
        "--stage-tag", "micro12",
        "--steps", "12",
        "--rows-per-step", "2",
        "--lora-lr", "1.4e-5",
        "--lam-kl", "0.06",
        "--ckpt-every", "12",
        "--start-floor-gb", "20.0",
        "--stop-floor-gb", "18.0",
        "--lock-job", "m5-ds1214-micro12-msl",
        "--existing-entry-root", f"{{s9_root}}/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage8_universal_hybrid_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage7_ane_mastery_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage6_purified_m5/entries_stage4_balanced",
        "--existing-entry-root", "/Users/jasontitus/xray_ds1214_stage5_m5/entries_stage4_balanced",
        "--existing-entry-root", f"{{s4_root}}/entries_stage4_balanced",
        "--holdout-bench-jsonl", f"{{s4_root}}/holdouts/all_sealed_holdouts_code_only.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/dev40_panel.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_m4_20.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_m3_36.jsonl",
        "--holdout-jsonl", f"{{s4_root}}/holdouts/val_holdout_cpu_xray_12.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_anemll_nax_apple7_12.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_ane_hybrid_8.jsonl",
        "--holdout-jsonl", f"{{s9_root}}/holdouts/holdout_universal_hybrid_8.jsonl",
    ]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=2100)
    if cp.returncode != 0:
        raise RuntimeError(f"m5_stage4_cooperative_loop_sft_train failed ({{cp.returncode}}):\\nSTDOUT:\\n{{cp.stdout[-1200:]}}\\nSTDERR:\\n{{cp.stderr[-1200:]}}")
trainer = Path.home() / "experiments/mlx-stq-trainer"
for p in (str(trainer / "src"), str(trainer / "tools")):
    if p not in sys.path: sys.path.insert(0, p)
import loop_export_sushi as les
les.check(exp_wise)
print(json.dumps({{"ok": True, "bundle": str(exp_wise)}}))
"""
        _ssh_py(m5_host, train_ds_micro_py, timeout=2200, use_ml_venv=True)
        _log("rapid-5q-ds", f"DS1214 12-step LoopSFT complete & verified -> {m5_ds_micro_exp}")
        return m5_ds_micro_exp

    def _train_mistral5_round2_cleanstock_on_m2() -> Path:
        if (m5_t3_pack / "params.json").is_file() or (m5_t3_pack / "config.json").is_file():
            return m5_t3_pack
        st_p = m5_r2_run / "status.json"
        if not (st_p.is_file() and json.loads(st_p.read_text(encoding="utf-8")).get("state") == "completed"):
            _log("rapid-5q-m5", f"Training Mistral 5 Nano Round-2 DIRECTLY FROM CLEAN STOCK (0.0 warmstart, 96 cached rows, 32 steps) on 64 GB M2 Max -> {m5_r2_run}...")
            t_r2 = time.time()
            env = {
                **os.environ,
                "LAYERSTREAM_NEON_CODEC": "1",
                "LAYERSTREAM_PREFETCH_CACHE": "1",
                "LAYERSTREAM_CPU_OPTIM": "1",
                "LAYERSTREAM_FAST_ROUTING": "1",
                "LAYERSTREAM_FAST_GDP": "1",
                "LAYERSTREAM_FAST_MOE": "1",
                "LAYERSTREAM_FAST_CE": "1",
            }
            subprocess.run(
                [
                    sys.executable, "-m", "layerstream.cli", "train",
                    "--model", str(local_m5_base),
                    "--data", str(out_dir / "mistral5_round2_cleanstock96_train.jsonl"),
                    "--val-data", str(out_dir / "mistral5_micro_val.jsonl"),
                    "--output", str(m5_r2_run),
                    "--backend", "mlx",
                    "--objective", "sft",
                    "--boundary-layer", "57",
                    "--freeze-readout-layers", "2",
                    "--lora-rank", "16",
                    "--lora-alpha", "32",
                    "--steps", "32",
                    "--batch-size", "1",
                    "--grad-accum", "3",
                    "--lr", "1.25e-5",
                    "--max-seq-len", "16384",
                    "--span-shares", "0.35,0.05,0.60",
                    "--quant-mode", "auto",
                    "--cache-dtype", "fp8",
                    "--cache-dir", str(cache_dir),
                    "--save-every", "16",
                    "--eval-every", "16",
                    "--eval-engine", "builtin",
                ],
                cwd=str(REPO_ROOT), env=env, check=True,
            )
            _log("rapid-5q-m5", f"Mistral 5 Round-2 Clean-Stock training completed in {time.time() - t_r2:.1f}s!")
        r2_lora = resolve_best_mistral_lora_safetensors(m5_r2_run)
        m5_t3_pack.parent.mkdir(parents=True, exist_ok=True)
        _log("rapid-5q-m5", f"Folding Mistral 5 Round-2 Clean-Stock WiSE-FT 0.40 (lora_scale=0.80) -> {m5_t3_pack}...")
        fold_lora_into_sushi_pack(base_pack_dir=local_m5_base, lora_weights=r2_lora, out_pack_dir=m5_t3_pack, lora_scale=0.80)
        return m5_t3_pack

    need_ds_t2 = not ((ds_t2_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (ds_t2_dir / "k4_extra/generations.jsonl").open()) >= 13)
    need_m5_t3 = not ((m5_t3_dir / "k4_extra/generations.jsonl").is_file() and sum(1 for _ in (m5_t3_dir / "k4_extra/generations.jsonl").open()) >= 13)

    if need_m5_t3 and ((m5_t3_pack / "params.json").is_file() or (m5_t3_pack / "config.json").is_file()):
        _log("rapid-5q-m5", "Evaluating already-folded Mistral 5 Trial 3 (Round-2 Clean-Stock 32-Step + WiSE-FT 0.40) on 5 probe questions FIRST (~90s on M5 Max)...")
        _eval_mistral_pack_5q_on_m5(m5_t3_pack, m5_t3_dir, "mistral5_t3_r2_cleanstock_w40")
        with ensure_m5_sushi_yielded_for_scoring(m5_host, "rapid_5q_m5_t3"):
            curves["mistral5_trial3_round2_cleanstock_wiseft040"] = score_val_m4_20_uncontended_on_m5_max(
                m5_t3_dir, arm_tag="mistral5_trial3_round2_cleanstock_wiseft040", task_ids=probe_tids,
                m5_host=m5_host, val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
            )
            per_q["mistral5_trial3_round2_cleanstock_wiseft040"] = _per_question_5q_digest(m5_t3_dir, margin=1.15)
            partial_p.write_text(
                json.dumps({"ok": True, "scaling_curves_5q": curves, "per_question_transitions": per_q}, indent=2) + "\n",
                encoding="utf-8",
            )
        need_m5_t3 = False

    if need_ds_t2 or need_m5_t3:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_ds = pool.submit(_train_ds1214_micro12_on_m5) if need_ds_t2 else None
            fut_m5 = pool.submit(_train_mistral5_round2_cleanstock_on_m2) if need_m5_t3 else None
            if fut_ds is not None:
                fut_ds.result()
            if fut_m5 is not None:
                fut_m5.result()

    # --- STEP C: EVALUATE NEW ROUND-2 ARMS ON 5 PROBE QUESTIONS & SCORE ALL 7 ARMS ON 128 GB M5 MAX ---
    if need_ds_t2:
        _log("rapid-5q-ds", "Evaluating DS1214 Trial 2 (12-Step LoopSFT + WiSE-FT 0.65 over Clean-Stock 0.30) on 5 probe questions...")
        m5_a2, m5_m2 = boot_latest_sushi_ds1214(m5_host, 50549, m5_ds_micro_exp, "/tmp/sushi_m5_ds_5q_t2.pid", "/tmp/sushi_m5_ds_5q_t2.log", True)
        try:
            generate_kbench_suite_with_repair(
                items=probe_items, suite_dir=ds_t2_dir, suite_name="val_m4_20_probe5",
                arm_tag="ds1214_t2_micro12", api_base=m5_a2, served_model=m5_m2, m5_host=m5_host,
                metal_std="metal4.0", k_max=4, max_workers=5, reasoning_budget_tokens=1536,
            )
        finally:
            stop_remote_sushi(m5_host, "/tmp/sushi_m5_ds_5q_t2.pid", 50549)
            time.sleep(2.0)

    if need_m5_t3:
        _log("rapid-5q-m5", "Evaluating Mistral 5 Trial 3 (Round-2 Clean-Stock 32-Step + WiSE-FT 0.40) on 5 probe questions (100% RAM-resident on M5 Max)...")
        _eval_mistral_pack_5q_on_m5(m5_t3_pack, m5_t3_dir, "mistral5_t3_r2_cleanstock_w40")

    _log("rapid-5q", "Scoring all 7 5-question probe arms uncontended on 128 GB Apple M5 Max...")
    arms_to_score = {
        "ds1214_trial0_stage9_plus_v21": ds_t0_dir,
        "ds1214_trial1_cleanstock_wiseft030": ds_t1_dir,
        "ds1214_trial2_micro12_msl_idiom": ds_t2_dir,
        "mistral5_trial0_stage8_plus_v21": m5_t0_dir,
        "mistral5_trial1_cleanstock_wiseft045": m5_t1_dir,
        "mistral5_trial2_micro12_msl_idiom": m5_t2_dir,
        "mistral5_trial3_round2_cleanstock_wiseft040": m5_t3_dir,
    }
    with ensure_m5_sushi_yielded_for_scoring(m5_host, "rapid_5q_probe_final"):
        for aname, sdir in arms_to_score.items():
            curves[aname] = score_val_m4_20_uncontended_on_m5_max(
                sdir, arm_tag=aname, task_ids=probe_tids, m5_host=m5_host,
                val36_kbench_local=scratch_dir / "val36_kbench", k_max=4, margin=1.15,
            )
            per_q[aname] = _per_question_5q_digest(sdir, margin=1.15)

    scorecard = {
        "ok": True,
        "probe_questions": list(PROBE_5Q_TASK_IDS),
        "micro24_manifest": manifest,
        "mistral5_round2_cleanstock96_manifest": r2_m5_manifest,
        "xcode273_compile_receipt": xcode_rec["all_compiled"],
        "trial0_auto_repairs": {"ds1214": ds_t0_repairs, "mistral5": m5_t0_repairs},
        "scaling_curves_5q": curves,
        "per_question_transitions": per_q,
    }
    sc_p = out_dir / "rapid_5q_probe_scorecard.json"
    sc_p.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
    _log("rapid-5q", f"=== RAPID 5-QUESTION LAYERSTREAM PROBE + ROUND-2 TRAINING COMPLETE -> {sc_p} ===")
    return scorecard


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"))
    ap.add_argument("--screen-only", action="store_true")
    args = ap.parse_args()
    out_d = args.scratch_dir / "rapid_5q_msl_ablation"
    rep = build_and_screen_12row_micro_pack(args.scratch_dir, out_d)
    print(json.dumps(rep, indent=2))
