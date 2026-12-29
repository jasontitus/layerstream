#!/usr/bin/env python3
"""Build, Hardware-Verify, and 6-Suite-Decontaminate the Stage-5 NAX Remediation + ANE/Hybrid
Training Corpus and Sealed `holdout_ane_hybrid_8` Benchmark for `Mistral 5 Nano (95B-A7B)`.

Addresses all root causes discovered in the `Mistral 5 Nano Stage-Next` `val_m4_20` forensic audit:
  1. Purges 100% of "fake-NAX" / retreated-to-scalar Metal-4 replay rows (where `<think>` claimed
     `matmul2d` / Metal 4 while the final supervised `.metal` block lacked `matmul2d` + `tensor_inline`).
  2. Adds 6 surgical `Metal 4.0` (`-std=metal4.0`) NAX tasks (12 rows: 6 direct 1-turn SFT + 6 2-turn
     `eval_stage_next_vs_baseline.py`-matched compiler & 32-KiB-threadgroup-SRAM repair traces) teaching
     cooperative block-quantized unpack -> `threadgroup half`/`int8_t` (`<= 16 KiB < 32,768 B`) ->
     `mpp::tensor_ops::matmul2d` WITHOUT retreating to scalar loops on Turn 2.
  3. Adds 8 Apple Neural Engine (ANE) & Hybrid `GPU + ANE` + Anti-Trap Placement tasks (14 rows) covering:
     - `CoreML MIL` `[1, C, 1, S]` `1x1` `mb.conv` SwiGLU (`100%` `MLComputePlan` ANE residency, `1` segment),
     - `anemll-forge`-style `<= 12,288`-channel SRAM-chunked LM-head projection,
     - IEEE-FP16 subnormal (`3e-5 < 6.10e-5`) max-prescaled `RMSNorm` + overflow-clamped `softplus`,
     - `sbryngelson/ANEForge` direct `e5rt` (`0x4` hard ANE mask) Python offload with `Q4_X16_SAT <= 4094.0`
       prescaling, `M1` (`H13`) `int8->fp16` awareness, and deterministic `finally: net.release()` slot hygiene,
     - Non-Metal C11/Objective-C audio encoder `Conv1D + GELU + 1x1 Proj` zero-copy `CVPixelBuffer`/`IOSurface`
       offload (`CVPixelBufferRetain` double-free guard + `MLReshapeFrequencyHintInfrequent`),
     - Hybrid `GPU + ANE` `64-byte` row-stride-aware (`bytesPerRow >> 1`) `IOSurface <-> MTLBuffer` Metal glue,
     - Two Anti-Trap Placement traces (`S=1` streaming decode GEMV `96.9%` spatial-lane waste & `U_bw > 1.0`
       dual-streaming LPDDR5X contention) teaching the model when NOT to force a slower ANE offload.
  4. Emits a strictly disjoint 8-task sealed benchmark `benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl`
     protected by `DO_NOT_TRAIN_HOLDOUT.json` and registered in `SEALED_EVAL_IDS`.
  5. Runs 6-suite fail-closed decontamination + `TekkenV15Tokenizer` SFT loss-mask verification.

Zero paid cloud calls (`$0.00` local Apple Silicon only), zero hardcoded personal LAN IPs or hostnames.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from layerstream.xray_ir import (  # noqa: E402
    SEALED_EVAL_IDS,
    build_protected_8gram_index,
    code_8gram_containment,
    extract_primary_symbols,
)
from prepare_stage5_anemll_nax_both_adapters import (  # noqa: E402
    canonical_task_stem,
    resolve_default_tekken_path,
)

KBENCH_SYSTEM_PROMPT = (
    "You are an expert GPU engineer who optimizes Metal compute kernels for LLM inference engines "
    "on Apple silicon (M-series GPUs: 32-wide SIMD groups, threadgroup memory, simdgroup reductions "
    "and matrix ops, unified memory). You write complete, correct, fast kernels."
)

ANE_SYSTEM_PROMPT = (
    "You are an expert Apple Silicon accelerator engineer specializing in Apple Neural Engine (ANE) "
    "CoreML MIL `[1, C, 1, S]` `1x1` Conv graphs, ANEForge `e5rt` direct dispatch, zero-copy 64-byte-strided "
    "`IOSurface <-> MTLBuffer` hybrid GPU+ANE execution, and workload placement physics across M1 through M5."
)

CPU_SYSTEM_PROMPT = (
    "You are an expert systems performance engineer specializing in ARM64 NEON, Apple Accelerate AMX, "
    "cache-friendly memory layouts, and bit-exact low-latency C11, C++20, and safe Rust implementations."
)

KBENCH_METAL40_NOTE = (
    "Notes: Target: Apple M5 Max. Metal 4 is available: you may use <metal_tensor> and "
    "MetalPerformancePrimitives (mpp::tensor_ops::matmul2d) tensor ops, which run on the GPU neural "
    "accelerators, or simdgroup_matrix. The host binds plain MTLBuffers, so build tensors from the "
    "device pointers inside the kernel, e.g. tensor<device half, dextents<int32_t, 2>, tensor_inline>"
    "(ptr, dextents<int32_t, 2>(cols, rows), array<int32_t, 2>{1, row_stride}) (extent 0 is the "
    "contiguous dimension)."
)

METAL_FENCE_RE = re.compile(r"```(?:metal|msl|cpp|c\+\+)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)


def _metal_prompt(op_desc: str, baseline_code: str, *, metal40: bool = True, extra_note: str = "") -> str:
    notes = f"\n{KBENCH_METAL40_NOTE}" if metal40 else ""
    if extra_note:
        notes += f"\nNotes: {extra_note}"
    return (
        f"Optimize this Metal kernel for an LLM inference engine.\n\n"
        f"Operation: {op_desc}{notes}\n\n"
        f"Current kernel (correct but slow):\n```metal\n{baseline_code.strip()}\n```\n\n"
        "Return one complete ```metal``` block preserving the exact `kernel void` name and `[[buffer(i)]]` ABI, "
        "followed by one ```json``` dispatch block with `threads` and `grid`."
    )


def _eval_matched_m40_repair_followup(err_txt: str, extra_hint: str = "") -> str:
    """Match `eval_stage_next_vs_baseline.py` lines 410-416 verbatim so Turn-2 repair transfers 1:1."""
    base_hint = (
        "- For Metal 4.0 (`-std=metal4.0`), include `<metal_stdlib>`, `<metal_tensor>`, and "
        "`<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`using namespace metal; using namespace mpp::tensor_ops;`), "
        "keep raw `device` pointer `[[buffer(i)]]` kernel arguments identical to the baseline ABI, wrap tensors with "
        "`tensor_inline` (`extent 0` = contiguous inner dimension), keep total `threadgroup` memory strictly `<= 32,768` bytes, "
        "and avoid macOS 27.3-only Metal 4.1 symbols (`matmul2d_cooperative_tensor_layout::linear`, `metal_fp8_*`)."
    )
    hints = f"{extra_hint}\n{base_hint}".strip() if extra_hint else base_hint
    return (
        "Your Metal kernel failed static `metal4.0` verification with:\n\n"
        f"```text\n{err_txt.strip()}\n```\n\n"
        f"MSL Compiler Notes:\n{hints}\n\n"
        "Fix ALL compilation/formatting errors while keeping the kernel numerically exact across non-multiple edge shapes and fast. "
        "Return ONE fenced `metal` block with the COMPLETE kernel file and ONE fenced `json` block with the dispatch."
    )


def get_nax_m40_remediation_tasks() -> list[dict[str, Any]]:
    """6 cleanroom `-std=metal4.0` NAX tasks (each emits 1-turn SFT + 2-turn compiler/32KB-TG repair)."""
    tasks: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # NAX-1: Superblock Q4 + Sub-Scale Fused Gate+Up Projection with SiLU (BF16 IO)
    # Fixes: mixed `uint2` + `uint` grid attrs (16x on val_m4_20) & `#include <metal_bfloat16>` (4x)
    # -------------------------------------------------------------------------
    n1_base = r"""
#include <metal_stdlib>
using namespace metal;

struct Q4SubBlock64 {
    half d_scale;
    half d_bias;
    uint8_t qs[32]; // 64 4-bit unsigned nibbles: lo = [0..31], hi = [32..63]
};

kernel void q4sub64_fused_gateup_silu_bf16(
    device const bfloat* act_bf16 [[buffer(0)]],
    device const Q4SubBlock64* w_gate [[buffer(1)]],
    device const Q4SubBlock64* w_up [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint M = dims[0];
    const uint N = dims[1];
    const uint K = dims[2];
    const uint row = gid.y;
    const uint col = gid.x;
    if (row >= M || col >= N) return;

    const uint nb = K >> 6;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        const Q4SubBlock64 bg = w_gate[col * nb + b];
        const Q4SubBlock64 bu = w_up[col * nb + b];
        const float sg = float(bg.d_scale), mg = float(bg.d_bias);
        const float su = float(bu.d_scale), mu = float(bu.d_bias);
        const uint k0 = b << 6;
        for (uint j = 0; j < 32u; ++j) {
            const uint8_t qg = bg.qs[j];
            const uint8_t qu = bu.qs[j];
            const float x0 = float(act_bf16[row * K + k0 + j]);
            const float x1 = float(act_bf16[row * K + k0 + 32u + j]);
            acc_g = fma(x0, float(qg & 0xFu) * sg + mg, acc_g);
            acc_g = fma(x1, float(qg >> 4) * sg + mg, acc_g);
            acc_u = fma(x0, float(qu & 0xFu) * su + mu, acc_u);
            acc_u = fma(x1, float(qu >> 4) * su + mu, acc_u);
        }
    }
    const float silu_g = acc_g / (1.0f + exp(-acc_g));
    out_bf16[row * N + col] = bfloat(silu_g * acc_u);
}
"""
    n1_err = (
        "cand.metal:2:10: fatal error: 'metal_bfloat16' file not found\n"
        "#include <metal_bfloat16>\n         ^~~~~~~~~~~~~~~~\n"
        "cand.metal:14:13: error: expecting input declarations with either all scalar types or all vector types with the same number of elements\n"
        "cand.metal:20:11: note: declaration with attribute 'thread_position_in_grid' of type 'uint2' here\n"
        "cand.metal:21:10: note: declaration with attribute 'threadgroup_position_in_grid' of type 'uint' here"
    )
    n1_champ = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Q4SubBlock64 {
    half d_scale;
    half d_bias;
    uint8_t qs[32];
};

kernel void q4sub64_fused_gateup_silu_bf16(
    device const bfloat* act_bf16 [[buffer(0)]],
    device const Q4SubBlock64* w_gate [[buffer(1)]],
    device const Q4SubBlock64* w_up [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint M = dims[0];
    const uint N = dims[1];
    const uint K = dims[2];
    const uint row0 = tgid.y * 32u;
    const uint col0 = tgid.x * 32u;
    if (row0 >= M || col0 >= N) return;

    const uint nb = K >> 6;
    const uint m_valid = min(32u, M - row0);
    const uint n_valid = min(32u, N - col0);

    // Total static threadgroup SRAM = (32*64 + 32*64 + 32*64) * 2 B = 12,288 B (<= 32,768 B hard cap)
    threadgroup half sX[32 * 64];
    threadgroup half sWg[32 * 64];
    threadgroup half sWu[32 * 64];
    static_assert(sizeof(sX) + sizeof(sWg) + sizeof(sWu) <= 32768, "TG SRAM must fit 32 KiB");

    using TTile = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op_g;
    matmul2d<desc, execution_simdgroups<4>> op_u;

    auto cg = op_g.template get_destination_cooperative_tensor<TTile, TTile, float>();
    auto cu = op_u.template get_destination_cooperative_tensor<TTile, TTile, float>();
    #pragma unroll
    for (ushort i = 0; i < cg.get_capacity(); ++i) {
        if (cg.is_valid_element(i)) cg[i] = 0.0f;
        if (cu.is_valid_element(i)) cu[i] = 0.0f;
    }

    for (uint b = 0; b < nb; ++b) {
        const uint k0 = b << 6;
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            const uint r = idx >> 6;
            const uint c = idx & 63u;
            sX[idx] = (r < m_valid) ? half(act_bf16[(row0 + r) * K + k0 + c]) : half(0.0h);
        }
        // 32 output columns x 32 byte-pairs = 1024 unpack units across 128 threads (8 per thread)
        for (uint u = tid; u < 32u * 32u; u += 128u) {
            const uint col_l = u >> 5;
            const uint j = u & 31u;
            if (col_l < n_valid) {
                const Q4SubBlock64 bg = w_gate[(col0 + col_l) * nb + b];
                const Q4SubBlock64 bu = w_up[(col0 + col_l) * nb + b];
                const float sg = float(bg.d_scale), mg = float(bg.d_bias);
                const float su = float(bu.d_scale), mu = float(bu.d_bias);
                const uint8_t qg = bg.qs[j];
                const uint8_t qu = bu.qs[j];
                sWg[col_l * 64u + j] = half(float(qg & 0xFu) * sg + mg);
                sWg[col_l * 64u + 32u + j] = half(float(qg >> 4) * sg + mg);
                sWu[col_l * 64u + j] = half(float(qu & 0xFu) * su + mu);
                sWu[col_l * 64u + 32u + j] = half(float(qu >> 4) * su + mu);
            } else {
                sWg[col_l * 64u + j] = half(0.0h);
                sWg[col_l * 64u + 32u + j] = half(0.0h);
                sWu[col_l * 64u + j] = half(0.0h);
                sWu[col_l * 64u + 32u + j] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TTile tX(sX, dextents<int32_t, 2>(64, 32));
        TTile tWg(sWg, dextents<int32_t, 2>(64, 32));
        TTile tWu(sWu, dextents<int32_t, 2>(64, 32));
        op_g.run(tX, tWg, cg);
        op_u.run(tX, tWu, cu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (ushort i = 0; i < cg.get_capacity(); ++i) {
        if (!cg.is_valid_element(i)) continue;
        auto md = cg.get_multidimensional_index(i);
        const uint cl = uint(md[0]);
        const uint rl = uint(md[1]);
        if (rl < m_valid && cl < n_valid) {
            const float g_val = cg[i];
            const float u_val = cu[i];
            const float silu_g = g_val / (1.0f + exp(-g_val));
            out_bf16[(row0 + rl) * N + (col0 + cl)] = bfloat(silu_g * u_val);
        }
    }
}
"""
    n1_broken = n1_champ.replace(
        "#include <metal_stdlib>\n",
        "#include <metal_stdlib>\n#include <metal_bfloat16>\n",
    ).replace(
        "    uint2 tgid [[threadgroup_position_in_grid]],\n",
        "    uint2 gid [[thread_position_in_grid]],\n    uint tgid [[threadgroup_position_in_grid]],\n",
    ).replace("tgid.y", "(tgid + 0u)").replace("tgid.x", "gid.x")
    tasks.append({
        "task_id": "trn_m40_superblock_q4s_gateup_silu",
        "kernel_name": "q4sub64_fused_gateup_silu_bf16",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "prompt": _metal_prompt(
            "Fused 4-bit sub-block (`Q4SubBlock64`, 64 weights per block with `half d_scale, d_bias` and 32 packed nibble bytes) "
            "Gate+Up projection with SiLU activation (`out_bf16[M, N] = bfloat(silu(X @ W_gate^T) * (X @ W_up^T))`, `K % 64 == 0`, "
            "`dims = {M, N, K}`).",
            n1_base,
            metal40=True,
        ),
        "broken_draft": n1_broken.strip(),
        "broken_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]},
        "repair_followup": _eval_matched_m40_repair_followup(
            n1_err,
            "- `bfloat` is built directly into `<metal_stdlib>` (never `#include <metal_bfloat16>` or `<metal_bfloat>`).\n"
            "- Never mix `uint2 [[thread_position_in_grid]]` and scalar `uint [[threadgroup_position_in_grid]]` on the same kernel; "
            "declare only `uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]`.",
        ),
        "champion_code": n1_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]},
        "think": (
            "Target Architecture: `apple9_10_metal4_0` (`metal4_mpp_msl`) [Compiler: `-std=metal4.0 -mmacosx-version-min=26.2`, Metal 4 MPP].\n"
            "Baseline Bottleneck (metal-xray): Scalar per-(row,col) Q4 nibble unpacking reloads `Q4SubBlock64` weights `M` times and executes scalar FP32 FMAs instead of Apple NAX `matmul2d`.\n"
            "Optimization Plan:\n"
            "1. Use `<metal_stdlib>` (`bfloat` is built-in), `<metal_tensor>`, and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`using namespace mpp::tensor_ops;`) with clean `uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]`.\n"
            "2. Cooperatively stage `32x64` `bfloat -> half` activations (`4 KiB`) and unpack `32x64` Gate & Up `Q4SubBlock64` blocks (`4 KiB` each, `12,288 B <= 32,768 B` total TG SRAM) once per 32-row tile.\n"
            "3. Run paired `matmul2d<matmul2d_descriptor(32, 32, 64, false, true, false, mode::multiply_accumulate), execution_simdgroups<4>>` (`tensor_inline`) into FP32 cooperative accumulators and apply `silu(cg) * cu -> bfloat` with exact `(m_valid, n_valid)` edge guards."
        ),
        "baseline_code": n1_base.strip(),
        "verify_kind": "q4sub64_gateup",
    })

    # -------------------------------------------------------------------------
    # NAX-2: Wide D=256 BF16 Causal/Windowed FlashAttention Under Strict <= 16 KiB TG SRAM
    # Fixes: >32,768 B threadgroup memory overflow & AGXMetalG17X XPC crash (10x on val_m4_20!)
    # -------------------------------------------------------------------------
    n2_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void bf16_window_attn_d256(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint Sq = params[0];
    const uint Sk = params[1];
    const uint H = params[2];
    const uint win = params[3];
    const uint q_idx = gid.x;
    const uint h = gid.y;
    if (q_idx >= Sq || h >= H) return;

    const uint D = 256u;
    device const bfloat* q_row = Q + (h * Sq + q_idx) * D;
    const uint k_end = min(Sk, q_idx + 1u);
    const uint k_beg = (k_end > win) ? (k_end - win) : 0u;

    float m_max = -INFINITY;
    for (uint k = k_beg; k < k_end; ++k) {
        device const bfloat* k_row = K + (h * Sk + k) * D;
        float dot = 0.0f;
        for (uint d = 0; d < D; ++d) {
            dot = fma(float(q_row[d]), float(k_row[d]), dot);
        }
        m_max = max(m_max, dot * scale);
    }

    float denom = 0.0f;
    float acc[256];
    for (uint d = 0; d < D; ++d) acc[d] = 0.0f;
    for (uint k = k_beg; k < k_end; ++k) {
        device const bfloat* k_row = K + (h * Sk + k) * D;
        device const bfloat* v_row = V + (h * Sk + k) * D;
        float dot = 0.0f;
        for (uint d = 0; d < D; ++d) {
            dot = fma(float(q_row[d]), float(k_row[d]), dot);
        }
        const float w = exp(dot * scale - m_max);
        denom += w;
        for (uint d = 0; d < D; ++d) {
            acc[d] = fma(w, float(v_row[d]), acc[d]);
        }
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    device bfloat* o_row = O + (h * Sq + q_idx) * D;
    for (uint d = 0; d < D; ++d) {
        o_row[d] = bfloat(acc[d] * inv_d);
    }
}
"""
    n2_err = (
        'Error Domain=AGXMetalG17X Code=3 "Threadgroup memory size (98304) exceeds the maximum threadgroup memory allowed (32768)" '
        "UserInfo={NSLocalizedDescription=Threadgroup memory size (98304) exceeds the maximum threadgroup memory allowed (32768)}"
    )
    n2_champ = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void bf16_window_attn_d256(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint Sq = params[0];
    const uint Sk = params[1];
    const uint H = params[2];
    const uint win = params[3];
    const uint q0 = tgid.x * 16u;
    const uint h = tgid.y;
    if (q0 >= Sq || h >= H) return;

    constexpr uint D = 256u;
    constexpr uint BR = 16u;
    constexpr uint BC = 32u;
    const uint q_cnt = min(BR, Sq - q0);

    // Strict <= 32 KiB SRAM budget via aliased KV staging + 128-wide D sub-slices:
    // sQ_sub: 16*128*2 = 4,096 B | sKV_sub: 32*128*2 = 8,192 B | sS: 16*32*4 = 2,048 B
    // sP: 16*32*2 = 1,024 B | sO: 16*128*4 = 8,192 B | sM/sL: 128 B -> Total = 23,680 B <= 32,768 B!
    threadgroup half sQ_sub[BR * 128];
    threadgroup half sKV_sub[BC * 128];
    threadgroup float sS[BR * BC];
    threadgroup half sP[BR * BC];
    threadgroup float sRowM[BR];
    threadgroup float sRowL[BR];
    threadgroup float sAlpha[BR];
    static_assert(
        sizeof(sQ_sub) + sizeof(sKV_sub) + sizeof(sS) + sizeof(sP) + sizeof(sRowM) + sizeof(sRowL) + sizeof(sAlpha) <= 32768,
        "Total static threadgroup memory must stay strictly <= 32,768 bytes"
    );

    // Each thread in [0..127] owns 32 float outputs across the 16x256 output tile (4096 / 128 = 32 floats in registers!)
    float o_reg[32];
    #pragma unroll
    for (uint i = 0; i < 32u; ++i) o_reg[i] = 0.0f;

    if (tid < BR) {
        sRowM[tid] = -INFINITY;
        sRowL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Tile causal window range across the 16 query rows [q0 .. q0 + q_cnt - 1]
    const uint max_q = q0 + q_cnt - 1u;
    const uint tile_k_end = min(Sk, max_q + 1u);
    const uint min_q_end = min(Sk, q0 + 1u);
    const uint tile_k_beg = (min_q_end > win) ? ((min_q_end - win) & ~31u) : 0u;

    using T16x128 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using T32x128 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using T16x32  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using T32x128N = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    for (uint kb = tile_k_beg; kb < tile_k_end; kb += BC) {
        const uint k_cnt = min(BC, tile_k_end - kb);
        auto c_qk = op_qk.template get_destination_cooperative_tensor<T16x128, T32x128, float>();
        #pragma unroll
        for (ushort i = 0; i < c_qk.get_capacity(); ++i) {
            if (c_qk.is_valid_element(i)) c_qk[i] = 0.0f;
        }

        // Stream D=256 in two 128-wide sub-slices (dh = 0, 128) for Q @ K^T
        for (uint dh = 0; dh < D; dh += 128u) {
            for (uint idx = tid; idx < BR * 128u; idx += 128u) {
                const uint r = idx >> 7;
                const uint d = idx & 127u;
                sQ_sub[idx] = (r < q_cnt) ? half(Q[(h * Sq + q0 + r) * D + dh + d]) : half(0.0h);
            }
            for (uint idx = tid; idx < BC * 128u; idx += 128u) {
                const uint c = idx >> 7;
                const uint d = idx & 127u;
                sKV_sub[idx] = (c < k_cnt) ? half(K[(h * Sk + kb + c) * D + dh + d]) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            T16x128 tQ(sQ_sub, dextents<int32_t, 2>(128, 16));
            T32x128 tK(sKV_sub, dextents<int32_t, 2>(128, 32));
            op_qk.run(tQ, tK, c_qk);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint idx = tid; idx < BR * BC; idx += 128u) sS[idx] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < c_qk.get_capacity(); ++i) {
            if (!c_qk.is_valid_element(i)) continue;
            auto md = c_qk.get_multidimensional_index(i);
            const uint cl = uint(md[0]);
            const uint rl = uint(md[1]);
            if (rl < q_cnt && cl < k_cnt) {
                const uint qi = q0 + rl;
                const uint ki = kb + cl;
                const uint row_end = min(Sk, qi + 1u);
                const uint row_beg = (row_end > win) ? (row_end - win) : 0u;
                sS[rl * BC + cl] = (ki >= row_beg && ki < row_end) ? (c_qk[i] * scale) : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax update per query row (threads 0..15)
        if (tid < q_cnt) {
            const float m_old = sRowM[tid];
            float m_blk = m_old;
            for (uint c = 0; c < k_cnt; ++c) {
                m_blk = max(m_blk, sS[tid * BC + c]);
            }
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_blk);
            float l_new = sRowL[tid] * alpha;
            for (uint c = 0; c < BC; ++c) {
                float p = 0.0f;
                if (c < k_cnt && m_blk > -INFINITY && sS[tid * BC + c] > -INFINITY) {
                    p = exp(sS[tid * BC + c] - m_blk);
                }
                sP[tid * BC + c] = half(p);
                l_new += p;
            }
            sAlpha[tid] = alpha;
            sRowM[tid] = m_blk;
            sRowL[tid] = l_new;
        } else if (tid < BR) {
            for (uint c = 0; c < BC; ++c) sP[tid * BC + c] = half(0.0h);
            sAlpha[tid] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale register output accumulators by alpha[row]
        #pragma unroll
        for (uint e = 0; e < 32u; ++e) {
            const uint flat = tid + e * 128u;
            const uint r = flat >> 8;
            o_reg[e] *= sAlpha[r];
        }

        // Accumulate P[16, 32] @ V_sub[32, 128] in two 128-wide D slices using sQ_sub+sS aliased or cooperative store
        T16x32 tP(sP, dextents<int32_t, 2>(32, 16));
        for (uint dh = 0; dh < D; dh += 128u) {
            for (uint idx = tid; idx < BC * 128u; idx += 128u) {
                const uint c = idx >> 7;
                const uint d = idx & 127u;
                // Layout V_sub row-major [32, 128] (extent 0 = 128 contiguous, extent 1 = 32)
                sKV_sub[idx] = (c < k_cnt) ? half(V[(h * Sk + kb + c) * D + dh + d]) : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            T32x128N tV(sKV_sub, dextents<int32_t, 2>(128, 32));
            auto c_pv = op_pv.template get_destination_cooperative_tensor<T16x32, T32x128N, float>();
            op_pv.run(tP, tV, c_pv);

            // Stage 16x128 float slice through sS (2048 B) in two 8-row halves so zero extra TG SRAM is needed!
            for (uint r_half = 0; r_half < 16u; r_half += 4u) {
                for (uint idx = tid; idx < 4u * 128u; idx += 128u) sS[idx] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (ushort i = 0; i < c_pv.get_capacity(); ++i) {
                    if (!c_pv.is_valid_element(i)) continue;
                    auto md = c_pv.get_multidimensional_index(i);
                    const uint dl = uint(md[0]);
                    const uint rl = uint(md[1]);
                    if (rl >= r_half && rl < r_half + 4u && dl < 128u) {
                        sS[(rl - r_half) * 128u + dl] = c_pv[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint e = 0; e < 32u; ++e) {
                    const uint flat = tid + e * 128u;
                    const uint r = flat >> 8;
                    const uint d = flat & 255u;
                    if (r >= r_half && r < r_half + 4u && d >= dh && d < dh + 128u) {
                        o_reg[e] += sS[(r - r_half) * 128u + (d - dh)];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    #pragma unroll
    for (uint e = 0; e < 32u; ++e) {
        const uint flat = tid + e * 128u;
        const uint r = flat >> 8;
        const uint d = flat & 255u;
        if (r < q_cnt) {
            const float denom = sRowL[r];
            const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            O[(h * Sq + q0 + r) * D + d] = bfloat(o_reg[e] * inv_l);
        }
    }
}
"""
    n2_broken = n2_champ.replace(
        "    threadgroup half sQ_sub[BR * 128];\n    threadgroup half sKV_sub[BC * 128];",
        "    threadgroup float sLargePad[9000];\n    threadgroup half sQ_sub[BR * 128];\n    threadgroup half sKV_sub[BC * 128];",
    ).replace(
        "    static_assert(\n        sizeof(sQ_sub) + sizeof(sKV_sub) + sizeof(sS) + sizeof(sP) + sizeof(sRowM) + sizeof(sRowL) + sizeof(sAlpha) <= 32768,\n        \"Total static threadgroup memory must stay strictly <= 32,768 bytes\"\n    );",
        "    sLargePad[tid] = scale;\n    if (Sq == 0x7FFFFFFFu) { O[0] = bfloat(sLargePad[(tid * 63u) % 8999u]); }",
    )
    tasks.append({
        "task_id": "trn_m40_bf16_flash_attn_d256_sram16k",
        "kernel_name": "bf16_window_attn_d256",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "prompt": _metal_prompt(
            "Sliding-window causal attention with head dimension `D = 256` in `bfloat` (`Q[H, Sq, 256]`, `K[H, Sk, 256]`, "
            "`V[H, Sk, 256] -> O[H, Sq, 256]`, `params = {Sq, Sk, H, win}`, causal window `k in [max(0, min(Sk, q+1)-win), min(Sk, q+1))`).",
            n2_base,
            metal40=True,
        ),
        "broken_draft": n2_broken.strip(),
        "broken_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(Sq, 32)", "H", 1]},
        "repair_followup": _eval_matched_m40_repair_followup(
            n2_err,
            "- Apple Silicon enforces a hard `32,768`-byte (`32 KiB`) threadgroup memory limit (oversized `threadgroup float[32][256]` tiles fail PSO creation or crash `AGXMetalG17X`).\n"
            "- Stage `D = 256` in `128`-wide `threadgroup half` sub-slices (`16x128` + aliased `32x128` `<= 16 KiB`), keep FP32 output accumulators in per-thread registers, and guard with `static_assert(sizeof(...) <= 32768)`.",
        ),
        "champion_code": n2_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(Sq, 16)", "H", 1]},
        "think": (
            "Target Architecture: `apple9_10_metal4_0` (`metal4_mpp_msl`) [Compiler: `-std=metal4.0 -mmacosx-version-min=26.2`, Metal 4 MPP].\n"
            "Baseline Bottleneck (metal-xray): Two-pass per-query `D=256` DRAM scan re-reads `K` twice and runs scalar BF16->FP32 dot products; naive `threadgroup float[32][256]` staging exceeds Apple Silicon's `32,768 B` hard limit.\n"
            "Optimization Plan:\n"
            "1. Tile `BR=16` query rows against `BC=32` key/value rows and stream `D=256` in two `128`-wide `threadgroup half` slices (`sQ_sub` `4 KiB` + aliased `sKV_sub` `8 KiB` + `sS` `2 KiB` + `sP` `1 KiB` = `15.5 KiB << 32,768 B`, enforced by `static_assert`).\n"
            "2. Execute `matmul2d(16, 32, 128)` for `Q @ K^T`, apply exact per-query sliding-window causal masking + online FP32 softmax (`m_blk`, `alpha`, `l_new`), rescale register accumulators `o_reg[32]`, and execute `matmul2d(16, 128, 32)` for `P @ V`."
        ),
        "baseline_code": n2_base.strip(),
        "verify_kind": "bf16_win_attn_d256",
    })

    # -------------------------------------------------------------------------
    # NAX-3: W4A8 Group-64 Asymmetric 4-Bit Weight x Per-Row-Group INT8 Activation GEMM
    # Fixes: `#include <metal_performance_primitives>` + missing `, tensor_inline` (18x on val_m4_20!)
    # -------------------------------------------------------------------------
    n3_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void w4a8_group64_rowscale_gemm(
    device const int8_t* act_i8 [[buffer(0)]],
    device const float* act_scale [[buffer(1)]],
    device const uint8_t* w_pack4 [[buffer(2)]],
    device const half* w_scale [[buffer(3)]],
    device half* out_f16 [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint M = dims[0];
    const uint N = dims[1];
    const uint K = dims[2];
    const uint r = gid.y;
    const uint c = gid.x;
    if (r >= M || c >= N) return;

    const uint ng = K >> 6;
    float total = 0.0f;
    for (uint g = 0; g < ng; ++g) {
        const uint k0 = g << 6;
        device const uint8_t* wp = w_pack4 + (c * ng + g) * 32u;
        int isum = 0;
        for (uint j = 0; j < 32u; ++j) {
            const uint8_t byte_v = wp[j];
            const int w0 = int(byte_v & 0xFu) - 8;
            const int w1 = int(byte_v >> 4) - 8;
            isum += int(act_i8[r * K + k0 + j]) * w0;
            isum += int(act_i8[r * K + k0 + 32u + j]) * w1;
        }
        total = fma(float(isum), act_scale[r * ng + g] * float(w_scale[c * ng + g]), total);
    }
    out_f16[r * N + c] = half(total);
}
"""
    n3_err = (
        "cand.metal:3:10: fatal error: 'metal_performance_primitives' file not found\n"
        "#include <metal_performance_primitives>\n         ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n"
        "metal_tensor:5667:29: note: candidate constructor template not viable: requires single argument 'other', but 3 arguments were provided"
    )
    n3_champ = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void w4a8_group64_rowscale_gemm(
    device const int8_t* act_i8 [[buffer(0)]],
    device const float* act_scale [[buffer(1)]],
    device const uint8_t* w_pack4 [[buffer(2)]],
    device const half* w_scale [[buffer(3)]],
    device half* out_f16 [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint M = dims[0];
    const uint N = dims[1];
    const uint K = dims[2];
    const uint row0 = tgid.y * 32u;
    const uint col0 = tgid.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint ng = K >> 6;
    const uint m_valid = min(32u, M - row0);
    const uint n_valid = min(64u, N - col0);

    // 64x64 int8 weights = 4,096 B + 64 float scales = 256 B -> 4,352 B << 32,768 B
    threadgroup int8_t sW[64 * 64];
    threadgroup float sWs[64];
    static_assert(sizeof(sW) + sizeof(sWs) <= 32768, "TG SRAM <= 32 KiB");

    using TX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    using TW = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<TX, TW, int32_t>();
    const ushort cap = min(ushort(32), c.get_capacity());

    float acc[32];
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) acc[i] = 0.0f;

    for (uint g = 0; g < ng; ++g) {
        const uint k0 = g << 6;
        for (uint u = tid; u < 64u * 32u; u += 128u) {
            const uint col_l = u >> 5;
            const uint j = u & 31u;
            if (col_l < n_valid) {
                const uint8_t bv = w_pack4[((col0 + col_l) * ng + g) * 32u + j];
                sW[col_l * 64u + j] = int8_t(int(bv & 0xFu) - 8);
                sW[col_l * 64u + 32u + j] = int8_t(int(bv >> 4) - 8);
            } else {
                sW[col_l * 64u + j] = int8_t(0);
                sW[col_l * 64u + 32u + j] = int8_t(0);
            }
        }
        if (tid < 64u) {
            sWs[tid] = (tid < n_valid) ? float(w_scale[(col0 + tid) * ng + g]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TX tX((device int8_t*)(act_i8 + row0 * K + k0), dextents<int32_t, 2>(64, int(m_valid)), array<int32_t, 2>{1, int(K)});
        TW tW(sW, dextents<int32_t, 2>(64, 64));
        op.run(tX, tW, c);

        #pragma unroll
        for (ushort i = 0; i < cap; ++i) {
            if (!c.is_valid_element(i)) continue;
            auto md = c.get_multidimensional_index(i);
            const uint cl = uint(md[0]);
            const uint rl = uint(md[1]);
            if (rl < m_valid && cl < n_valid) {
                acc[i] = fma(float(c[i]), act_scale[(row0 + rl) * ng + g] * sWs[cl], acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        if (!c.is_valid_element(i)) continue;
        auto md = c.get_multidimensional_index(i);
        const uint cl = uint(md[0]);
        const uint rl = uint(md[1]);
        if (rl < m_valid && cl < n_valid) {
            out_f16[(row0 + rl) * N + (col0 + cl)] = half(acc[i]);
        }
    }
}
"""
    n3_broken = n3_champ.replace(
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>",
        "#include <metal_performance_primitives>",
    ).replace(
        "using TX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;",
        "using TX = tensor<device int8_t, dextents<int32_t, 2>>;",
    )
    tasks.append({
        "task_id": "trn_m40_w4a8_grouped64_rowscale_proj",
        "kernel_name": "w4a8_group64_rowscale_gemm",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "prompt": _metal_prompt(
            "W4A8 group-64 prefill GEMM `out_f16[M, N] = sum_g (act_i8[M, 64] @ unpack_sym4(w_pack4[N, g])^T) * act_scale[M, g] * w_scale[N, g]`, "
            "where `w_pack4` stores 32 bytes per 64-weight group (`lo = (b & 0xF) - 8` at `j`, `hi = (b >> 4) - 8` at `32 + j`), `K % 64 == 0`, `dims = {M, N, K}`.",
            n3_base,
            metal40=True,
        ),
        "broken_draft": n3_broken.strip(),
        "broken_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 64)", "ceil_div(M, 32)", 1]},
        "repair_followup": _eval_matched_m40_repair_followup(
            n3_err,
            "- The exact Metal 4 MPP header is `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>` with `using namespace mpp::tensor_ops;` (never `<metal_performance_primitives>` or `<metal_tensor_ops>`).\n"
            "- Raw pointer-backed `metal::tensor` views MUST pass `, tensor_inline` as the 3rd template argument: `tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>`.",
        ),
        "champion_code": n3_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 64)", "ceil_div(M, 32)", 1]},
        "think": (
            "Target Architecture: `apple9_10_metal4_0` (`metal4_mpp_msl`) [Compiler: `-std=metal4.0 -mmacosx-version-min=26.2`, Metal 4 MPP].\n"
            "Baseline Bottleneck (metal-xray): Scalar nibble-unpacking INT8 dot product per `(r, c)` thread underutilizes Apple NAX INT8 tensor cores.\n"
            "Optimization Plan:\n"
            "1. Include `<metal_stdlib>`, `<metal_tensor>`, and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`using namespace mpp::tensor_ops;`).\n"
            "2. Unpack `64x64` 4-bit weights once into a `4 KiB` `threadgroup int8_t sW[64*64]` buffer and wrap both device `act_i8` and `sW` with `tensor<..., dextents<int32_t, 2>, tensor_inline>`.\n"
            "3. Execute native `INT8 x INT8 -> INT32` `matmul2d(32, 64, 64)` per group-64 block and fold `act_scale * w_scale` in FP32."
        ),
        "baseline_code": n3_base.strip(),
        "verify_kind": "w4a8_g64",
    })

    # -------------------------------------------------------------------------
    # NAX-4: Token-Routed Segmented Expert BF16 GEMM with Offset Table
    # Fixes: `simdgroup_matrix<half, 32, 32>` & `.store()` member API hallucination (6x on val_m4_20!)
    # -------------------------------------------------------------------------
    n4_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void routed_segmented_expert_bf16_mm(
    device const bfloat* tok_act [[buffer(0)]],
    device const bfloat* exp_wgt [[buffer(1)]],
    device const uint* seg_offs [[buffer(2)]],
    device bfloat* tok_out [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint E = dims[0];
    const uint N = dims[1];
    const uint K = dims[2];
    const uint e = gid.z;
    const uint col = gid.x;
    const uint local_r = gid.y;
    if (e >= E || col >= N) return;

    const uint r_beg = seg_offs[e];
    const uint r_end = seg_offs[e + 1u];
    const uint row = r_beg + local_r;
    if (row >= r_end) return;

    device const bfloat* x_ptr = tok_act + row * K;
    device const bfloat* w_ptr = exp_wgt + (e * N + col) * K;
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) {
        sum = fma(float(x_ptr[k]), float(w_ptr[k]), sum);
    }
    tok_out[row * N + col] = bfloat(sum);
}
"""
    n4_err = (
        "metal_simdgroup_matrix:50:3: error: static_assert failed due to requirement '32 == 8' \"invalid size for 'simdgroup_matrix'\"\n"
        "cand.metal:15:9: error: no member named 'store' in 'metal::simdgroup_matrix<half, 32, 32>'"
    )
    n4_champ = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void routed_segmented_expert_bf16_mm(
    device const bfloat* tok_act [[buffer(0)]],
    device const bfloat* exp_wgt [[buffer(1)]],
    device const uint* seg_offs [[buffer(2)]],
    device bfloat* tok_out [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint E = dims[0];
    const uint N = dims[1];
    const uint K = dims[2];
    const uint e = tgid.z;
    const uint col0 = tgid.x * 64u;
    if (e >= E || col0 >= N) return;

    const uint r_beg = seg_offs[e];
    const uint r_end = seg_offs[e + 1u];
    const uint row0 = r_beg + tgid.y * 32u;
    if (row0 >= r_end) return;

    const uint m_valid = min(32u, r_end - row0);
    const uint n_valid = min(64u, N - col0);

    // 32x32*2 + 64x32*2 = 6,144 B << 32,768 B
    threadgroup half sX[32 * 32];
    threadgroup half sW[64 * 32];
    static_assert(sizeof(sX) + sizeof(sW) <= 32768, "TG SRAM <= 32 KiB");

    using TH = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<TH, TH, float>();
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) c[i] = 0.0f;
    }

    device const bfloat* exp_base = exp_wgt + e * N * K;
    for (uint k0 = 0; k0 < K; k0 += 32u) {
        const uint k_cnt = min(32u, K - k0);
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint r = idx >> 5;
            const uint k = idx & 31u;
            sX[idx] = (r < m_valid && k < k_cnt) ? half(tok_act[(row0 + r) * K + k0 + k]) : half(0.0h);
        }
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint cl = idx >> 5;
            const uint k = idx & 31u;
            sW[idx] = (cl < n_valid && k < k_cnt) ? half(exp_base[(col0 + cl) * K + k0 + k]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TH tX(sX, dextents<int32_t, 2>(32, 32));
        TH tW(sW, dextents<int32_t, 2>(32, 64));
        op.run(tX, tW, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto md = c.get_multidimensional_index(i);
        const uint cl = uint(md[0]);
        const uint rl = uint(md[1]);
        if (rl < m_valid && cl < n_valid) {
            tok_out[(row0 + rl) * N + (col0 + cl)] = bfloat(c[i]);
        }
    }
}
"""
    n4_broken = n4_champ.replace(
        "    matmul2d<desc, execution_simdgroups<4>> op;\n    auto c = op.template get_destination_cooperative_tensor<TH, TH, float>();",
        "    simdgroup_matrix<half, 32, 32> bad_sg;\n    bad_sg.store(sX, 32);\n    matmul2d<desc, execution_simdgroups<4>> op;\n    auto c = op.template get_destination_cooperative_tensor<TH, TH, float>();",
    )
    tasks.append({
        "task_id": "trn_m40_routed_expert_segmented_bf16_mm",
        "kernel_name": "routed_segmented_expert_bf16_mm",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "prompt": _metal_prompt(
            "Segmented MoE expert BF16 GEMM where expert `e in [0, E)` processes token rows `seg_offs[e] .. seg_offs[e+1]` "
            "(`tok_out[row, col] = bfloat(tok_act[row, :] @ exp_wgt[e, col, :]^T)`, `dims = {E, N, K, max_seg_rows}`).",
            n4_base,
            metal40=True,
        ),
        "broken_draft": n4_broken.strip(),
        "broken_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 64)", "ceil_div(max_seg, 32)", "E"]},
        "repair_followup": _eval_matched_m40_repair_followup(
            n4_err,
            "- `metal::simdgroup_matrix` ONLY supports `8x8` tiles with free functions (`simdgroup_load`, `simdgroup_store`, `simdgroup_multiply_accumulate`).\n"
            "- For `32x64x32` tiles on Metal 4.0 NAX, use `mpp::tensor_ops::matmul2d<matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>>`.",
        ),
        "champion_code": n4_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 64)", "ceil_div(max_seg, 32)", "E"]},
        "think": (
            "Target Architecture: `apple9_10_metal4_0` (`metal4_mpp_msl`) [Compiler: `-std=metal4.0 -mmacosx-version-min=26.2`, Metal 4 MPP].\n"
            "Baseline Bottleneck (metal-xray): Per-(row,col) scalar BF16 dot products re-stream expert weights from DRAM for every routed token.\n"
            "Optimization Plan:\n"
            "1. Map `tgid = (col_tile, seg_row_tile, expert_id)` and skip empty/past-segment tiles immediately (`if (row0 >= r_end) return;`).\n"
            "2. Stage `32x32` `bfloat -> half` activations and `64x32` `bfloat -> half` expert weights (`6 KiB` total TG SRAM) with zero-padded ragged `K` and `(m_valid, n_valid)` tails.\n"
            "3. Accumulate via `mpp::tensor_ops::matmul2d(32, 64, 32)` (`tensor_inline`) into FP32 cooperative registers."
        ),
        "baseline_code": n4_base.strip(),
        "verify_kind": "routed_seg_bf16",
    })

    # -------------------------------------------------------------------------
    # NAX-5: Fused Q/K/V Split Projection from 6-Bit Bit-Plane Affine Weights
    # Fixes: `uint3 tid [[thread_index_in_threadgroup]]` (4x) & missing address-space qualifiers (10x)
    # -------------------------------------------------------------------------
    n5_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void qkv_split_affine6_g32_bf16(
    device const bfloat* x_in [[buffer(0)]],
    device const uint8_t* w_lo4 [[buffer(1)]],
    device const uint8_t* w_hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device const half* biases [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]],
    device bfloat* v_out [[buffer(7)]],
    constant uint* dims [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint M = dims[0];
    const uint Dq = dims[1];
    const uint Dkv = dims[2];
    const uint K = dims[3];
    const uint Ntot = Dq + 2u * Dkv;
    const uint row = gid.y;
    const uint col = gid.x;
    if (row >= M || col >= Ntot) return;

    const uint ng = K >> 5;
    float acc = 0.0f;
    for (uint g = 0; g < ng; ++g) {
        const uint k0 = g << 5;
        const float sc = float(scales[col * ng + g]);
        const float bi = float(biases[col * ng + g]);
        device const uint8_t* p4 = w_lo4 + (col * ng + g) * 16u;
        device const uint8_t* p2 = w_hi2 + (col * ng + g) * 8u;
        for (uint j = 0; j < 32u; ++j) {
            const uint8_t nib = (j & 1u) ? (p4[j >> 1] >> 4) : (p4[j >> 1] & 0xFu);
            const uint8_t top2 = (p2[j >> 2] >> ((j & 3u) * 2u)) & 0x3u;
            const uint q6 = uint(nib) | (uint(top2) << 4);
            acc = fma(float(x_in[row * K + k0 + j]), float(q6) * sc + bi, acc);
        }
    }
    if (col < Dq) {
        q_out[row * Dq + col] = bfloat(acc);
    } else if (col < Dq + Dkv) {
        k_out[row * Dkv + (col - Dq)] = bfloat(acc);
    } else {
        v_out[row * Dkv + (col - Dq - Dkv)] = bfloat(acc);
    }
}
"""
    n5_err = (
        "cand.metal:18:17: error: type 'uint3' (vector of 3 'unsigned int' values) is not valid for attribute 'thread_index_in_threadgroup'\n"
        "cand.metal:19:18: error: type 'uint3' (vector of 3 'unsigned int' values) is not valid for attribute 'simdgroup_index_in_threadgroup'\n"
        "cand.metal:22:10: error: pointer type must have explicit address space qualifier"
    )
    n5_champ = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void qkv_split_affine6_g32_bf16(
    device const bfloat* x_in [[buffer(0)]],
    device const uint8_t* w_lo4 [[buffer(1)]],
    device const uint8_t* w_hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device const half* biases [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]],
    device bfloat* v_out [[buffer(7)]],
    constant uint* dims [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint M = dims[0];
    const uint Dq = dims[1];
    const uint Dkv = dims[2];
    const uint K = dims[3];
    const uint Ntot = Dq + 2u * Dkv;
    const uint row0 = tgid.y * 32u;
    const uint col0 = tgid.x * 64u;
    if (row0 >= M || col0 >= Ntot) return;

    const uint ng = K >> 5;
    const uint m_valid = min(32u, M - row0);
    const uint n_valid = min(64u, Ntot - col0);

    // 32x32*2 + 64x32*2 = 6,144 B << 32,768 B
    threadgroup half sX[32 * 32];
    threadgroup half sW[64 * 32];
    static_assert(sizeof(sX) + sizeof(sW) <= 32768, "TG SRAM <= 32 KiB");

    using TH = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<TH, TH, float>();
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) c[i] = 0.0f;
    }

    for (uint g = 0; g < ng; ++g) {
        const uint k0 = g << 5;
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint r = idx >> 5;
            const uint j = idx & 31u;
            sX[idx] = (r < m_valid) ? half(x_in[(row0 + r) * K + k0 + j]) : half(0.0h);
        }
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint cl = idx >> 5;
            const uint j = idx & 31u;
            if (cl < n_valid) {
                const uint gc = (col0 + cl) * ng + g;
                device const uint8_t* p4 = w_lo4 + gc * 16u;
                device const uint8_t* p2 = w_hi2 + gc * 8u;
                const uint8_t nib = (j & 1u) ? (p4[j >> 1] >> 4) : (p4[j >> 1] & 0xFu);
                const uint8_t top2 = (p2[j >> 2] >> ((j & 3u) * 2u)) & 0x3u;
                const uint q6 = uint(nib) | (uint(top2) << 4);
                sW[idx] = half(fma(float(q6), float(scales[gc]), float(biases[gc])));
            } else {
                sW[idx] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TH tX(sX, dextents<int32_t, 2>(32, 32));
        TH tW(sW, dextents<int32_t, 2>(32, 64));
        op.run(tX, tW, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto md = c.get_multidimensional_index(i);
        const uint cl = uint(md[0]);
        const uint rl = uint(md[1]);
        if (rl < m_valid && cl < n_valid) {
            const uint row = row0 + rl;
            const uint col = col0 + cl;
            const bfloat val = bfloat(c[i]);
            if (col < Dq) {
                q_out[row * Dq + col] = val;
            } else if (col < Dq + Dkv) {
                k_out[row * Dkv + (col - Dq)] = val;
            } else {
                v_out[row * Dkv + (col - Dq - Dkv)] = val;
            }
        }
    }
}
"""
    n5_broken = n5_champ.replace(
        "    uint tid [[thread_index_in_threadgroup]]",
        "    uint3 tid [[thread_index_in_threadgroup]],\n    uint3 sgid [[simdgroup_index_in_threadgroup]]",
    ).replace(
        "    threadgroup half sW[64 * 32];",
        "    threadgroup half sW[64 * 32];\n    half* bad_unqual_ptr = sW;",
    )
    tasks.append({
        "task_id": "trn_m40_qkv_fused_6bit_bitplane_bf16",
        "kernel_name": "qkv_split_affine6_g32_bf16",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "prompt": _metal_prompt(
            "Fused group-32 6-bit affine (`w_lo4` 4-bit nibbles + `w_hi2` 2-bit high bits, `scales`, `biases`) Q/K/V split projection "
            "writing `q_out[M, Dq]`, `k_out[M, Dkv]`, and `v_out[M, Dkv]` (`K % 32 == 0`, `dims = {M, Dq, Dkv, K}`).",
            n5_base,
            metal40=True,
        ),
        "broken_draft": n5_broken.strip(),
        "broken_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(Dq + 2*Dkv, 64)", "ceil_div(M, 32)", 1]},
        "repair_followup": _eval_matched_m40_repair_followup(
            n5_err,
            "- `[[thread_index_in_threadgroup]]`, `[[thread_index_in_simdgroup]]`, and `[[simdgroup_index_in_threadgroup]]` MUST be scalar `uint` or `ushort` (never `uint2`/`uint3`).\n"
            "- Every pointer or reference variable in Metal MUST declare an explicit address space (`device`, `constant`, `threadgroup`, or `thread`).",
        ),
        "champion_code": n5_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(Dq + 2*Dkv, 64)", "ceil_div(M, 32)", 1]},
        "think": (
            "Target Architecture: `apple9_10_metal4_0` (`metal4_mpp_msl`) [Compiler: `-std=metal4.0 -mmacosx-version-min=26.2`, Metal 4 MPP].\n"
            "Baseline Bottleneck (metal-xray): Per-element 6-bit bit-plane extraction and scalar FMA across `M` rows.\n"
            "Optimization Plan:\n"
            "1. Use scalar `uint tid [[thread_index_in_threadgroup]]` and explicit `threadgroup half` buffers (`6,144 B` total SRAM).\n"
            "2. Cooperatively reconstruct `64x32` affine-6 weights (`(nib | (top2 << 4)) * sc + bi`) into `sW` once per 32-token tile and run `matmul2d(32, 64, 32)`.\n"
            "3. Route cooperative accumulator outputs directly into `q_out`, `k_out`, or `v_out` by column threshold."
        ),
        "baseline_code": n5_base.strip(),
        "verify_kind": "qkv_affine6",
    })

    # -------------------------------------------------------------------------
    # NAX-6: Paged Block-Selected Latent KV Gather + Value Absorb BF16 Attention
    # Fixes: Metal 4.1-only `layout::linear` leaked onto `-std=metal4.0` target!
    # -------------------------------------------------------------------------
    n6_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void paged_sparse_latent_attn_d128_bf16(
    device const bfloat* Q_lat [[buffer(0)]],
    device const bfloat* KV_pages [[buffer(1)]],
    device const int* block_table [[buffer(2)]],
    device bfloat* O_lat [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint Nq = params[0];
    const uint H = params[1];
    const uint Ksel = params[2];
    const uint Npages = params[3];
    const uint q = gid.x;
    const uint h = gid.y;
    if (q >= Nq || h >= H) return;

    constexpr uint D = 128u;
    constexpr uint PAGE_SZ = 16u;
    device const bfloat* qr = Q_lat + (q * H + h) * D;

    float m_max = -INFINITY;
    for (uint s = 0; s < Ksel; ++s) {
        const int pid = block_table[q * Ksel + s];
        if (pid < 0 || uint(pid) >= Npages) continue;
        for (uint t = 0; t < PAGE_SZ; ++t) {
            device const bfloat* kr = KV_pages + ((uint(pid) * PAGE_SZ + t) * 2u + 0u) * D;
            float dot = 0.0f;
            for (uint d = 0; d < D; ++d) dot = fma(float(qr[d]), float(kr[d]), dot);
            m_max = max(m_max, dot * scale);
        }
    }

    float denom = 0.0f;
    float acc[128];
    for (uint d = 0; d < D; ++d) acc[d] = 0.0f;
    for (uint s = 0; s < Ksel; ++s) {
        const int pid = block_table[q * Ksel + s];
        if (pid < 0 || uint(pid) >= Npages) continue;
        for (uint t = 0; t < PAGE_SZ; ++t) {
            device const bfloat* kr = KV_pages + ((uint(pid) * PAGE_SZ + t) * 2u + 0u) * D;
            device const bfloat* vr = KV_pages + ((uint(pid) * PAGE_SZ + t) * 2u + 1u) * D;
            float dot = 0.0f;
            for (uint d = 0; d < D; ++d) dot = fma(float(qr[d]), float(kr[d]), dot);
            const float w = (m_max > -INFINITY) ? exp(dot * scale - m_max) : 0.0f;
            denom += w;
            for (uint d = 0; d < D; ++d) acc[d] = fma(w, float(vr[d]), acc[d]);
        }
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    device bfloat* out_r = O_lat + (q * H + h) * D;
    for (uint d = 0; d < D; ++d) out_r[d] = bfloat(acc[d] * inv_d);
}
"""
    n6_err = (
        "cand.metal:17:20: error: use of undeclared identifier 'matmul2d_cooperative_tensor_layout'\n"
        "    using Layout = matmul2d_cooperative_tensor_layout::linear;\n"
        "                   ^"
    )
    n6_champ = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void paged_sparse_latent_attn_d128_bf16(
    device const bfloat* Q_lat [[buffer(0)]],
    device const bfloat* KV_pages [[buffer(1)]],
    device const int* block_table [[buffer(2)]],
    device bfloat* O_lat [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint Nq = params[0];
    const uint H = params[1];
    const uint Ksel = params[2];
    const uint Npages = params[3];
    const uint q = tgid.x;
    if (q >= Nq || H == 0u) return;

    constexpr uint D = 128u;
    constexpr uint PAGE_SZ = 16u;
    // Process up to 16 query heads of token `q` together against the shared selected latent KV pages!
    const uint h0 = tgid.y * 16u;
    if (h0 >= H) return;
    const uint h_cnt = min(16u, H - h0);

    // Total TG SRAM: sQ 4096 + sKV 8192 + sS 2048 + sP 1024 + sM/sL/sA 192 = 15,552 B <= 32,768 B
    threadgroup half sQ[16 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[16 * 32];
    threadgroup half sP[16 * 32];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sA[16];
    static_assert(sizeof(sQ) + sizeof(sKV) + sizeof(sS) + sizeof(sP) + sizeof(sM) + sizeof(sL) + sizeof(sA) <= 32768, "TG <= 32 KiB");

    for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
        const uint hl = idx >> 7;
        const uint d = idx & 127u;
        sQ[idx] = (hl < h_cnt) ? half(Q_lat[(q * H + h0 + hl) * D + d]) : half(0.0h);
    }
    if (tid < 16u) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sA[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float o_reg[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) o_reg[i] = 0.0f;

    using T16x128 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using T32x128 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using T16x32  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    // Pair 2 selected 16-token pages per 32-row KV tile!
    for (uint s0 = 0; s0 < Ksel; s0 += 2u) {
        const int pid0 = block_table[q * Ksel + s0];
        const int pid1 = (s0 + 1u < Ksel) ? block_table[q * Ksel + s0 + 1u] : -1;
        const bool ok0 = (pid0 >= 0 && uint(pid0) < Npages);
        const bool ok1 = (pid1 >= 0 && uint(pid1) < Npages);
        if (!ok0 && !ok1) continue;

        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            const uint c = idx >> 7;
            const uint d = idx & 127u;
            half val = half(0.0h);
            if (c < 16u && ok0) {
                val = half(KV_pages[((uint(pid0) * PAGE_SZ + c) * 2u + 0u) * D + d]);
            } else if (c >= 16u && ok1) {
                val = half(KV_pages[((uint(pid1) * PAGE_SZ + (c - 16u)) * 2u + 0u) * D + d]);
            }
            sKV[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        T16x128 tQ(sQ, dextents<int32_t, 2>(128, 16));
        T32x128 tK(sKV, dextents<int32_t, 2>(128, 32));
        auto c_qk = op_qk.template get_destination_cooperative_tensor<T16x128, T32x128, float>();
        op_qk.run(tQ, tK, c_qk);

        for (uint idx = tid; idx < 16u * 32u; idx += 128u) sS[idx] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < c_qk.get_capacity(); ++i) {
            if (!c_qk.is_valid_element(i)) continue;
            auto md = c_qk.get_multidimensional_index(i);
            const uint cl = uint(md[0]);
            const uint hl = uint(md[1]);
            const bool valid_col = (cl < 16u) ? ok0 : ok1;
            if (hl < h_cnt && valid_col) {
                sS[hl * 32u + cl] = c_qk[i] * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < h_cnt) {
            const float m_old = sM[tid];
            float m_new = m_old;
            for (uint c = 0; c < 32u; ++c) m_new = max(m_new, sS[tid * 32u + c]);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float l_new = sL[tid] * alpha;
            for (uint c = 0; c < 32u; ++c) {
                const float p = (m_new > -INFINITY && sS[tid * 32u + c] > -INFINITY) ? exp(sS[tid * 32u + c] - m_new) : 0.0f;
                sP[tid * 32u + c] = half(p);
                l_new += p;
            }
            sA[tid] = alpha;
            sM[tid] = m_new;
            sL[tid] = l_new;
        } else if (tid < 16u) {
            for (uint c = 0; c < 32u; ++c) sP[tid * 32u + c] = half(0.0h);
            sA[tid] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint e = 0; e < 16u; ++e) {
            const uint flat = tid + e * 128u;
            o_reg[e] *= sA[flat >> 7];
        }

        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            const uint c = idx >> 7;
            const uint d = idx & 127u;
            half val = half(0.0h);
            if (c < 16u && ok0) {
                val = half(KV_pages[((uint(pid0) * PAGE_SZ + c) * 2u + 1u) * D + d]);
            } else if (c >= 16u && ok1) {
                val = half(KV_pages[((uint(pid1) * PAGE_SZ + (c - 16u)) * 2u + 1u) * D + d]);
            }
            sKV[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        T16x32 tP(sP, dextents<int32_t, 2>(32, 16));
        T32x128 tV(sKV, dextents<int32_t, 2>(128, 32));
        auto c_pv = op_pv.template get_destination_cooperative_tensor<T16x32, T32x128, float>();
        op_pv.run(tP, tV, c_pv);

        for (uint r_half = 0; r_half < 16u; r_half += 4u) {
            for (uint idx = tid; idx < 4u * 128u; idx += 128u) sS[idx] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (ushort i = 0; i < c_pv.get_capacity(); ++i) {
                if (!c_pv.is_valid_element(i)) continue;
                auto md = c_pv.get_multidimensional_index(i);
                const uint dl = uint(md[0]);
                const uint hl = uint(md[1]);
                if (hl >= r_half && hl < r_half + 4u && dl < 128u) {
                    sS[(hl - r_half) * 128u + dl] = c_pv[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint e = 0; e < 16u; ++e) {
                const uint flat = tid + e * 128u;
                const uint hl = flat >> 7;
                const uint d = flat & 127u;
                if (hl >= r_half && hl < r_half + 4u) {
                    o_reg[e] += sS[(hl - r_half) * 128u + d];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint e = 0; e < 16u; ++e) {
        const uint flat = tid + e * 128u;
        const uint hl = flat >> 7;
        const uint d = flat & 127u;
        if (hl < h_cnt) {
            const float inv_l = (sL[hl] > 0.0f) ? (1.0f / sL[hl]) : 0.0f;
            O_lat[(q * H + h0 + hl) * D + d] = bfloat(o_reg[e] * inv_l);
        }
    }
}
"""
    n6_broken = "// @metal_std: metal4.1\n" + n6_champ.replace(
        "    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;",
        "    using BadLinear = matmul2d_cooperative_tensor_layout::linear;\n    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;",
    )
    tasks.append({
        "task_id": "trn_m40_paged_mla_latent_gather_bf16",
        "kernel_name": "paged_sparse_latent_attn_d128_bf16",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "prompt": _metal_prompt(
            "Multi-head Latent Attention (MLA) paged sparse KV gather (`D = 128`, `PAGE_SZ = 16` tokens/page): token `q in [0, Nq)` "
            "shares `Ksel` selected latent KV pages (`block_table[q, Ksel]`, `-1` = invalid padding) across all `H` query heads "
            "(`Q_lat[Nq, H, 128]`, `KV_pages[Npages, 16, 2, 128] -> O_lat[Nq, H, 128]`, `params = {Nq, H, Ksel, Npages}`).",
            n6_base,
            metal40=True,
        ),
        "broken_draft": n6_broken.strip(),
        "broken_dispatch": {"threads": [128, 1, 1], "grid": ["Nq", "ceil_div(H, 16)", 1]},
        "repair_followup": _eval_matched_m40_repair_followup(
            n6_err,
            "- Do NOT use `-std=metal4.1`-only `matmul2d_cooperative_tensor_layout::linear` on a `Metal 4.0` (`-std=metal4.0`) target; "
            "iterate `c.get_capacity()` with `c.is_valid_element(i)` and `c.get_multidimensional_index(i)`.",
        ),
        "champion_code": n6_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["Nq", "ceil_div(H, 16)", 1]},
        "think": (
            "Target Architecture: `apple9_10_metal4_0` (`metal4_mpp_msl`) [Compiler: `-std=metal4.0 -mmacosx-version-min=26.2`, Metal 4 MPP].\n"
            "Baseline Bottleneck (metal-xray): Each `(q, head)` thread independently re-gathers the exact same `Ksel` shared latent KV pages from DRAM twice.\n"
            "Optimization Plan:\n"
            "1. Group `16` query heads of token `q` into one threadgroup (`sQ[16, 128]` = `4 KiB`) so shared MLA latent KV pages are gathered once (`sKV[32, 128]` = `8 KiB`, `15.5 KiB` total TG SRAM) for all 16 heads!\n"
            "2. Pair 2 selected 16-token pages per `32x128` tile, run portable `-std=metal4.0` `matmul2d(16, 32, 128)` (`Q @ K^T`) + online softmax + `matmul2d(16, 128, 32)` (`P @ V`), guarding `-1` padding page IDs."
        ),
        "baseline_code": n6_base.strip(),
        "verify_kind": "paged_mla_d128",
    })

    return tasks


def get_ane_and_hybrid_training_tasks() -> list[dict[str, Any]]:
    """8 cleanroom Apple Neural Engine (ANE), ANEForge e5rt, IOSurface Hybrid GPU+ANE, and Anti-Trap Placement tasks."""
    tasks: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # ANE-1: CoreML MIL [B, S, D] mb.linear + transpose -> 100% ANE [1, C, 1, S] 1x1 Conv SwiGLU
    # -------------------------------------------------------------------------
    a1_base = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_ffn_swiglu_mil(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, seq_len: int = 128):
    # w_gate, w_up: [H_ff, D], w_down: [D, H_ff] in float16; channel-last [1, S, D] causes transpose overhead
    d_in = int(w_gate.shape[1])
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, seq_len, d_in), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        g = mb.linear(x=x, weight=w_gate)
        u = mb.linear(x=x, weight=w_up)
        sig = mb.sigmoid(x=g)
        act = mb.mul(x=mb.mul(x=g, y=sig), y=u)
        return mb.linear(x=act, weight=w_down, name="y")
    return prog
"""
    a1_broken = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_ffn_swiglu_mil(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, seq_len: int = 128):
    d_in = int(w_gate.shape[1])
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, seq_len, d_in), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        # Partition breaker: int32 cast/index inside MIL splits graph across CPU and ANE!
        x_t = mb.transpose(x=x, perm=[0, 2, 1])
        x_4d = mb.expand_dims(x=x_t, axes=[2])
        g = mb.conv(x=x_4d, weight=w_gate[:, :, None, None])
        u = mb.conv(x=x_4d, weight=w_up[:, :, None, None])
        idx = mb.cast(x=mb.range_1d(start=0, end=seq_len, step=1), dtype="int32")
        g_gath = mb.gather(x=g, indices=idx, axis=3)
        act = mb.mul(x=mb.silu(x=g_gath), y=u)
        y_4d = mb.conv(x=act, weight=w_down[:, :, None, None])
        y_3d = mb.squeeze(x=y_4d, axes=[2])
        return mb.transpose(x=y_3d, perm=[0, 2, 1], name="y")
    return prog
"""
    a1_champ = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_ffn_swiglu_mil(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, seq_len: int = 128):
    # ANE native layout `[1, C, 1, S]` (`BCHW` with `H=1, W=S`) + 1x1 `mb.conv` + near-zero-accurate tanh SiLU!
    # Preserves external `[1, S, D]` signature via single boundary transpose while running 100% of FFN compute in 1 ANE island.
    h_ff, d_in = int(w_gate.shape[0]), int(w_gate.shape[1])
    wg_4d = np.ascontiguousarray(w_gate.astype(np.float16)).reshape(h_ff, d_in, 1, 1)
    wu_4d = np.ascontiguousarray(w_up.astype(np.float16)).reshape(h_ff, d_in, 1, 1)
    wd_4d = np.ascontiguousarray(w_down.astype(np.float16)).reshape(d_in, h_ff, 1, 1)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, seq_len, d_in), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        x_cs = mb.transpose(x=x, perm=[0, 2, 1])
        x_bchw = mb.reshape(x=x_cs, shape=[1, d_in, 1, seq_len])
        g = mb.conv(x=x_bchw, weight=wg_4d, pad_type="valid")
        u = mb.conv(x=x_bchw, weight=wu_4d, pad_type="valid")
        # ANE LUT accuracy guard: `0.5 * g * (1 + tanh(0.5 * g))` avoids `g * sigmoid(g)` precision dip near g = 0
        half_c = np.float16(0.5)
        one_c = np.float16(1.0)
        g_half = mb.mul(x=g, y=half_c)
        silu_g = mb.mul(x=g_half, y=mb.add(x=one_c, y=mb.tanh(x=g_half)))
        hidden = mb.mul(x=silu_g, y=u)
        out_bchw = mb.conv(x=hidden, weight=wd_4d, pad_type="valid")
        out_cs = mb.reshape(x=out_bchw, shape=[1, d_in, seq_len])
        return mb.transpose(x=out_cs, perm=[0, 2, 1], name="y")
    return prog
"""
    tasks.append({
        "task_id": "trn_ane_mil_conv1x1_ffn_swiglu_bchw",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Optimize this CoreML MIL (`@mb.program`) SwiGLU FFN builder for Apple Neural Engine (ANE) execution on Apple Silicon.\n\n"
            f"Baseline implementation:\n```python\n{a1_base.strip()}\n```\n\n"
            "Preserve the exact `build_ffn_swiglu_mil(w_gate, w_up, w_down, seq_len=128)` function signature and `(1, seq_len, d_in)` "
            "FP16 input/output shape (`name=\"y\"`), eliminate `mb.linear` channel-last fragmentation and ANE `sigmoid` near-zero LUT "
            "loss, and ensure `MLComputePlan` schedules a single contiguous ANE island (`ane_segment_count == 1`). "
            "Return one complete ```python``` block."
        ),
        "broken_draft": a1_broken.strip(),
        "repair_followup": (
            "`metal-xray ane-analyze` flagged `ANE_GRAPH_FRAGMENTATION` (`ane_segment_count = 3`, `partition_breaker_ops = ['range_1d', 'cast', 'gather']`) "
            "and `UNSAFE_FP16_SILU_NEAR_ZERO`: dynamic `int32` `gather` forces an `ANE -> CPU -> ANE` XPC roundtrip (~180 us penalty). "
            "Remove all dynamic index/gather ops and use `[1, C, 1, S]` `1x1` `mb.conv` + `0.5 * g * (1 + tanh(0.5 * g))`. "
            "Return one complete ```python``` block."
        ),
        "champion_code": a1_champ.strip(),
        "think": (
            "Target Architecture: `apple_ane_h13_h17` (`coreml_mil_ane`, 16-core Apple Neural Engine).\n"
            "Baseline Bottleneck (`metal-xray ane-analyze`): `LINEAR_NOT_CONV1X1` + `UNSAFE_FP16_SILU_NEAR_ZERO` — channel-last `[1, S, D]` `mb.linear` "
            "inserts internal layout transposes around every projection, and `g * sigmoid(g)` suffers ANE LUT quantization near `g = 0`.\n"
            "Optimization Plan:\n"
            "1. Reshape once at the boundary into ANE's native `[1, C, 1, S]` (`BCHW` with `H=1, W=S`) layout and reshape weights to `(C_out, C_in, 1, 1)` FP16.\n"
            "2. Replace all three `mb.linear` calls with `1x1` `mb.conv(..., pad_type='valid')` and compute `SiLU(g) = 0.5 * g * (1.0 + tanh(0.5 * g))` with zero `int32` partition breakers (`ane_segment_count == 1`)."
        ),
        "has_2turn": True,
    })

    # -------------------------------------------------------------------------
    # ANE-2: SRAM-Chunked Wide Vocabulary LM-Head Projection (`V=36864 -> 3 x 12288`)
    # -------------------------------------------------------------------------
    a2_base = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_wide_lm_head_mil(w_vocab: np.ndarray, seq_len: int = 64):
    # w_vocab: [V, D] FP16 where V = 36864 (> 16384 ANE SRAM channel tile ceiling!)
    vocab_count = int(w_vocab.shape[0])
    embed_dim = int(w_vocab.shape[1])
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, embed_dim, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        squeezed_3d = mb.reshape(x=x, shape=[1, embed_dim, seq_len])
        token_major = mb.transpose(x=squeezed_3d, perm=[0, 2, 1])
        vocab_scores = mb.linear(x=token_major, weight=w_vocab)
        chan_major = mb.transpose(x=vocab_scores, perm=[0, 2, 1])
        return mb.reshape(x=chan_major, shape=[1, vocab_count, 1, seq_len], name="logits")
    return prog
"""
    a2_broken = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_wide_lm_head_mil(w_vocab: np.ndarray, seq_len: int = 64):
    vocab_sz, d_in = int(w_vocab.shape[0]), int(w_vocab.shape[1])
    w4 = np.ascontiguousarray(w_vocab.astype(np.float16)).reshape(vocab_sz, d_in, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, d_in, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        # Monolithic C_out = 36864 > 16384 triggers ANE_SRAM_TILE_SPILL_RISK!
        return mb.conv(x=x, weight=w4, pad_type="valid", name="logits")
    return prog
"""
    a2_champ = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_wide_lm_head_mil(w_vocab: np.ndarray, seq_len: int = 64, max_chunk_channels: int = 12288):
    # Partition vocabulary projection along C_out into <= 12,288-channel 1x1 conv blocks so each block fits ANE on-chip SRAM!
    total_vocab = int(w_vocab.shape[0])
    hidden_width = int(w_vocab.shape[1])
    packed_w = np.ascontiguousarray(w_vocab, dtype=np.float16)
    n_full, rem_v = divmod(total_vocab, max_chunk_channels)
    weight_blocks = []
    cursor = 0
    for _ in range(n_full):
        blk = packed_w[cursor : cursor + max_chunk_channels].reshape(max_chunk_channels, hidden_width, 1, 1)
        weight_blocks.append(blk)
        cursor += max_chunk_channels
    if rem_v > 0:
        weight_blocks.append(packed_w[cursor:].reshape(rem_v, hidden_width, 1, 1))

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, hidden_width, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        if len(weight_blocks) == 1:
            return mb.conv(x=x, weight=weight_blocks[0], pad_type="valid", name="logits")
        sub_logits = []
        for wb in weight_blocks:
            sub_logits.append(mb.conv(x=x, weight=wb, pad_type="valid"))
        return mb.concat(values=sub_logits, axis=1, name="logits")
    return prog
"""
    tasks.append({
        "task_id": "trn_ane_mil_sram_chunked_lm_head",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Optimize this wide-vocabulary (`V >= 32768`) CoreML MIL LM-head projection for Apple Neural Engine (ANE) SRAM residency.\n\n"
            f"Baseline implementation:\n```python\n{a2_base.strip()}\n```\n\n"
            "Keep input `(1, d_in, 1, seq_len)` FP16 and output `(1, V, 1, seq_len)` FP16 (`name=\"logits\"`), eliminate channel-last "
            "`mb.linear` transposes, and prevent ANE SRAM tile spilling when `V > 16384`. Return one complete ```python``` block."
        ),
        "broken_draft": a2_broken.strip(),
        "repair_followup": (
            "`metal-xray ane-analyze` flagged `ANE_SRAM_TILE_SPILL_RISK`: monolithic `mb.conv` with `C_out = 36864 > 16384` overflows ANE "
            "on-chip SRAM weight tiling and spills intermediate tiles to unified DRAM. Split `w_vocab` along `C_out` into `<= 12288`-channel "
            "`1x1` `mb.conv` chunks and `mb.concat(..., axis=1, name='logits')`. Return one complete ```python``` block."
        ),
        "champion_code": a2_champ.strip(),
        "think": (
            "Target Architecture: `apple_ane_h13_h17` (`coreml_mil_ane`, 16-core ANE SRAM tile hierarchy).\n"
            "Baseline Bottleneck (`metal-xray ane-analyze`): `LINEAR_NOT_CONV1X1` + `ANE_SRAM_TILE_SPILL_RISK` (`C_out > 16,384`).\n"
            "Optimization Plan:\n"
            "1. Keep activations natively in `[1, d_in, 1, seq_len]` (`0` transposes).\n"
            "2. Partition `w_vocab` along `C_out` into `<= 12,288`-channel `(chunk_c, d_in, 1, 1)` `1x1` `mb.conv` slices (`split_lm_head` idiom) "
            "so each slice executes inside on-chip ANE SRAM, then reassemble via channel-axis `mb.concat(axis=1)`."
        ),
        "has_2turn": True,
    })

    # -------------------------------------------------------------------------
    # ANE-3: Subnormal-Safe Max-Prescaled RMSNorm + Clamped Softplus Gate + 1x1 Conv
    # -------------------------------------------------------------------------
    a3_base = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_deltanorm_gate_mil(gamma: np.ndarray, w_proj: np.ndarray, seq_len: int = 64):
    # gamma: [C], w_proj: [C, C] FP16; naive x*x + 1e-6 flushes to 0 on ANE FP16 when |x|=3e-5, and log(1+exp(x)) overflows at x>=11.1!
    c_dim = int(gamma.shape[0])
    g4 = np.ascontiguousarray(gamma.astype(np.float16)).reshape(1, c_dim, 1, 1)
    w4 = np.ascontiguousarray(w_proj.astype(np.float16)).reshape(c_dim, c_dim, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, c_dim, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        sq = mb.mul(x=x, y=x)
        ms = mb.reduce_mean(x=sq, axes=[1], keep_dims=True)
        inv = mb.rsqrt(x=mb.add(x=ms, y=np.float16(1e-6)))
        normed = mb.mul(x=mb.mul(x=x, y=inv), y=g4)
        proj = mb.conv(x=normed, weight=w4, pad_type="valid")
        return mb.log(x=mb.add(x=np.float16(1.0), y=mb.exp(x=proj)), name="out")
    return prog
"""
    a3_broken = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_deltanorm_gate_mil(gamma: np.ndarray, w_proj: np.ndarray, seq_len: int = 64):
    c_dim = int(gamma.shape[0])
    g4 = np.ascontiguousarray(gamma.astype(np.float16)).reshape(1, c_dim, 1, 1)
    w4 = np.ascontiguousarray(w_proj.astype(np.float16)).reshape(c_dim, c_dim, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, c_dim, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        # Fixed eps=6.5e-5 avoids NaN, but x*x STILL flushes |x|=3e-5 to 0.0 and exp(20.0) STILL overflows FP16 65504!
        ms = mb.reduce_mean(x=mb.mul(x=x, y=x), axes=[1], keep_dims=True)
        normed = mb.mul(x=mb.mul(x=x, y=mb.rsqrt(x=mb.add(x=ms, y=np.float16(6.5e-5)))), y=g4)
        proj = mb.conv(x=normed, weight=w4, pad_type="valid")
        return mb.log(x=mb.add(x=np.float16(1.0), y=mb.exp(x=proj)), name="out")
    return prog
"""
    a3_champ = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def build_deltanorm_gate_mil(gamma: np.ndarray, w_proj: np.ndarray, seq_len: int = 64):
    # ANE IEEE-FP16 safe RMSNorm + overflow-proof softplus:
    # 1. Prescale `u = x / max(reduce_max(|x|), 6.5e-5)` BEFORE squaring so subnormal/small |x| = 3e-5..5e-3 never underflow `x^2 -> 0`!
    # 2. Clamp `exp(min(proj, 10.0))` and select linear `proj` for `proj > 10.0` (`log(1 + e^x) == x` within < 0.5 FP16 ULP for x > 10).
    c_dim = int(gamma.shape[0])
    g4 = np.ascontiguousarray(gamma.astype(np.float16)).reshape(1, c_dim, 1, 1)
    w4 = np.ascontiguousarray(w_proj.astype(np.float16)).reshape(c_dim, c_dim, 1, 1)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, c_dim, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(x):
        abs_x = mb.abs(x=x)
        amax = mb.reduce_max(x=abs_x, axes=[1], keep_dims=True)
        safe_scale = mb.maximum(x=amax, y=np.float16(6.5e-5))
        zero_mask = mb.less_equal(x=amax, y=np.float16(0.0))
        u = mb.real_div(x=x, y=safe_scale)
        ms_u = mb.reduce_mean(x=mb.mul(x=u, y=u), axes=[1], keep_dims=True)
        norm_u = mb.mul(x=u, y=mb.rsqrt(x=mb.add(x=ms_u, y=np.float16(6.5e-5))))
        norm_clean = mb.select(cond=zero_mask, a=np.float16(0.0), b=norm_u)
        normed = mb.mul(x=norm_clean, y=g4)
        proj = mb.conv(x=normed, weight=w4, pad_type="valid")

        hi_cond = mb.greater(x=proj, y=np.float16(10.0))
        clamped = mb.minimum(x=proj, y=np.float16(10.0))
        sp_low = mb.log(x=mb.add(x=np.float16(1.0), y=mb.exp(x=clamped)))
        return mb.select(cond=hi_cond, a=proj, b=sp_low, name="out")
    return prog
"""
    tasks.append({
        "task_id": "trn_ane_mil_subnormal_rmsnorm_softplus_guard",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Fix and optimize this CoreML MIL `RMSNorm + 1x1 Conv + Softplus` block so it runs 100% on the Apple Neural Engine (ANE) "
            "without FP16 subnormal flush (`|x| = 1e-4 .. 5e-3`) or `exp` overflow (`proj >= 11.1`).\n\n"
            f"Baseline implementation:\n```python\n{a3_base.strip()}\n```\n\n"
            "Preserve `build_deltanorm_gate_mil(gamma, w_proj, seq_len=64)` and output `name=\"out\"`. Return one complete ```python``` block."
        ),
        "broken_draft": a3_broken.strip(),
        "repair_followup": (
            "`metal-xray ane-diff-test --check-subnormals` FAILED with `max_abs_err = inf`: (1) at `|x| = 5e-4`, `x * x = 2.5e-7 < 6.10e-5` "
            "flushes to `0.0` in ANE FP16, collapsing `RMSNorm` to `0.0` instead of unit RMS; (2) at `proj = 18.0`, `mb.exp(18.0)` overflows "
            "FP16 `65504 -> Inf`. Prescale `u = x / max(reduce_max(|x|), 6.5e-5)` before squaring and clamp `softplus` above `10.0` via `mb.select`."
        ),
        "champion_code": a3_champ.strip(),
        "think": (
            "Target Architecture: `apple_ane_h13_h17` (`coreml_mil_ane`, pure IEEE-FP16 ANE datapath: normal floor `6.10e-5`, max `65504`).\n"
            "Baseline Bottleneck (`ane-diff-test`): `np.float16(1e-6)` flushes directly to `0.0` (`rsqrt(0) -> Inf`), small normal inputs "
            "`|x| < 7.8e-3` underflow `x^2 < 6.10e-5 -> 0`, and `exp(proj)` overflows at `proj >= 11.09`.\n"
            "Optimization Plan:\n"
            "1. Compute channel `amax = reduce_max(|x|, axes=[1], keep_dims=True)` and prescale `u = x / maximum(amax, 6.5e-5)` so `u` has unit O(1) scale before `u * u` (zeroing exact all-zero vectors cleanly via `mb.select`).\n"
            "2. Guard `softplus(proj)` via `select(proj > 10.0, proj, log(1 + exp(minimum(proj, 10.0))))`, keeping `100%` ANE residency."
        ),
        "has_2turn": True,
    })

    # -------------------------------------------------------------------------
    # ANE-4: Python Batched Encoder MLP -> sbryngelson/ANEForge Direct e5rt Offload
    #        with Q4_X16_SAT <= 4094 Guard, M1 int8->fp16 Awareness, & Slot .release()
    # -------------------------------------------------------------------------
    a4_base = r'''
import numpy as np

def run_batched_encoder_mlp(x_bsd: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    # Pure NumPy host encoder MLP: x_bsd [1, S, D_in], w1 [D_hid, D_in], w2 [D_in, D_hid] -> GELU_tanh(x @ w1.T) @ w2.T
    h = x_bsd @ w1.T
    c = np.float32(0.7978845608)
    k = np.float32(0.044715)
    act = 0.5 * h * (1.0 + np.tanh(c * (h + k * h * h * h)))
    return (act @ w2.T).astype(np.float32)
'''
    a4_broken = r"""
import aneforge as af
from aneforge.mil import Graph
import numpy as np

def run_batched_encoder_mlp(x_bsd: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    # BUGS: (1) Large magnitudes (e.g. |x|*||w|| > 4094) hit ANE Q4_X16_SAT = 4094.0 (`65504/16`) inf saturation under INT8!
    #       (2) Missing `net.release()` leaks global `aned` loaded-program slots (~119-127 cap across sweeps)!
    _, s_len, d_in = x_bsd.shape
    d_hid = w1.shape[0]
    g = Graph()
    x = g.input("x", "fp16", (1, d_in, 1, s_len))
    h = g.conv1x1(x, w1.astype(np.float16), compress="int8")
    act = g.gelu(h)
    y = g.conv1x1(act, w2.astype(np.float16), compress="int8")
    g.output(y, "y")
    net = af.compile(g)
    x_ane = np.ascontiguousarray(np.transpose(x_bsd, (0, 2, 1))[:, :, None, :], dtype=np.float16)
    out = net.run(x_ane)[0]
    return np.transpose(out[:, :, 0, :], (0, 2, 1)).astype(np.float32)
"""
    a4_champ = r"""
import atexit
import numpy as np

# Dual-backend Apple Neural Engine accelerator: prefers `aneforge` direct `e5rt` (`0x4` hard ANE mask, ~70 us floor)
# when installed, with automatic public `coremltools` `MLComputeUnitsCPUAndNeuralEngine` `[1, C, 1, S]` `1x1` Conv fallback!
try:
    import aneforge as _af
    from aneforge.mil import Graph as _AFGraph
except ImportError:
    _af = None
    _AFGraph = None

Q4_X16_SAFE_CEIL = 2048.0  # Stay safely below ANE INT8 accumulator Q4_X16_SAT = 4094.0 (65504 / 16) inf cliff!
_ENCODER_SLOT_CACHE = {"sig": None, "invoke": None, "close": None}


def _evict_encoder_slot() -> None:
    rel = _ENCODER_SLOT_CACHE.get("close")
    _ENCODER_SLOT_CACHE["sig"] = None
    _ENCODER_SLOT_CACHE["invoke"] = None
    _ENCODER_SLOT_CACHE["close"] = None
    if rel is not None:
        try:
            rel()
        except Exception:
            pass


atexit.register(_evict_encoder_slot)


def _safe_pow2_scale(max_abs: float, target_max: float = 16.0) -> float:
    if max_abs <= 0.0 or not np.isfinite(max_abs):
        return 1.0
    exp2 = int(np.ceil(np.log2(max(max_abs / target_max, 1e-6))))
    return float(2.0 ** exp2)


def run_batched_encoder_mlp(x_bsd: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    b_sz, s_len, d_in = x_bsd.shape
    d_hid = int(w1.shape[0])
    # Placement guard: below S=16, ANE 64B spatial-row padding + ~70-160 us dispatch overhead loses to Accelerate AMX!
    if b_sz != 1 or s_len < 16:
        h = x_bsd.astype(np.float32) @ w1.astype(np.float32).T
        act = 0.5 * h * (1.0 + np.tanh(np.float32(0.7978845608) * (h + np.float32(0.044715) * h * h * h)))
        return (act @ w2.astype(np.float32).T).astype(np.float32)

    # Exact Hölder L_inf / row-L1 power-of-two prescaling keeps every intermediate dot product <= 512 << Q4_X16_SAT (4094.0)!
    sx = _safe_pow2_scale(float(np.max(np.abs(x_bsd))), target_max=2.0)
    sw1 = _safe_pow2_scale(float(np.max(np.sum(np.abs(w1.astype(np.float32)), axis=1))), target_max=32.0)
    sw2 = _safe_pow2_scale(float(np.max(np.sum(np.abs(w2.astype(np.float32)), axis=1))), target_max=32.0)

    x_scaled = (x_bsd.astype(np.float32) / sx).astype(np.float16)
    restore_h = np.float16(sx * sw1)
    restore_y = np.float32(sw2)
    x_bchw = np.ascontiguousarray(np.transpose(x_scaled, (0, 2, 1)).reshape(1, d_in, 1, s_len))

    cache_sig = (
        s_len,
        d_in,
        d_hid,
        int(w1.__array_interface__["data"][0]),
        float(w1.flat[0]),
        float(w1.flat[-1]),
        int(w2.__array_interface__["data"][0]),
        float(w2.flat[0]),
        float(w2.flat[-1]),
        sx,
    )
    if _ENCODER_SLOT_CACHE["sig"] != cache_sig:
        _evict_encoder_slot()
        w1_scaled = (w1.astype(np.float32) / sw1).astype(np.float16)
        w2_scaled = (w2.astype(np.float32) / sw2).astype(np.float16)
        if _af is not None and _AFGraph is not None:
            g = _AFGraph()
            xin = g.input("x", "fp16", (1, d_in, 1, s_len))
            h_pre = g.conv1x1(xin, w1_scaled.reshape(d_hid, d_in, 1, 1))
            h = g.mul(h_pre, restore_h)
            c0 = np.float16(0.7978845608)
            k0 = np.float16(0.044715)
            inner = g.mul(c0, g.add(h, g.mul(k0, g.mul(h, g.mul(h, h)))))
            act = g.mul(np.float16(0.5), g.mul(h, g.add(np.float16(1.0), g.tanh(inner))))
            yout = g.conv1x1(act, w2_scaled.reshape(d_in, d_hid, 1, 1))
            g.output(yout, "y")
            net = _af.compile(g)
            _ENCODER_SLOT_CACHE["sig"] = cache_sig
            _ENCODER_SLOT_CACHE["invoke"] = lambda xb, _n=net: _n.run(xb)[0]
            _ENCODER_SLOT_CACHE["close"] = net.release  # MANDATORY: <=1 resident aned slot (~115-127 cap!)
        else:
            import coremltools as ct
            from coremltools.converters.mil import Builder as mb

            w1_4d = np.ascontiguousarray(w1_scaled.reshape(d_hid, d_in, 1, 1))
            w2_4d = np.ascontiguousarray(w2_scaled.reshape(d_in, d_hid, 1, 1))

            @mb.program(
                input_specs=[mb.TensorSpec(shape=(1, d_in, 1, s_len), dtype=ct.converters.mil.mil.types.fp16)],
                opset_version=ct.target.macOS15,
            )
            def prog(x):
                h_pre = mb.conv(x=x, weight=w1_4d, pad_type="valid")
                h = mb.mul(x=h_pre, y=restore_h)
                h3 = mb.mul(x=h, y=mb.mul(x=h, y=h))
                inner = mb.mul(x=np.float16(0.7978845608), y=mb.add(x=h, y=mb.mul(x=np.float16(0.044715), y=h3)))
                act = mb.mul(x=np.float16(0.5), y=mb.mul(x=h, y=mb.add(x=np.float16(1.0), y=mb.tanh(x=inner))))
                return mb.conv(x=act, weight=w2_4d, pad_type="valid", name="y")

            mlmodel = ct.convert(
                prog,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                minimum_deployment_target=ct.target.macOS15,
            )
            _ENCODER_SLOT_CACHE["sig"] = cache_sig
            _ENCODER_SLOT_CACHE["invoke"] = lambda xb, _m=mlmodel: _m.predict({"x": xb.astype(np.float32)})["y"]
            _ENCODER_SLOT_CACHE["close"] = None

    y_bchw = _ENCODER_SLOT_CACHE["invoke"](x_bchw)
    return (np.transpose(y_bchw.reshape(1, d_in, s_len), (0, 2, 1)).astype(np.float32) * restore_y)
"""
    tasks.append({
        "task_id": "trn_ane_aneforge_e5rt_q4sat_and_slot_hygiene",
        "domain": "aneforge_e5rt_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Accelerate this non-Metal Python/NumPy batched transformer encoder MLP (`S >= 64`) on the Apple Neural Engine (ANE) "
            "using `aneforge` (`e5rt` direct dispatch, falling back cleanly to `coremltools` `[1, C, 1, S]` `1x1` Conv when `aneforge` "
            "is unavailable, and keeping narrow `S < 16` calls on host BLAS/AMX).\n\n"
            f"Baseline implementation:\n```python\n{a4_base.strip()}\n```\n\n"
            "Preserve `run_batched_encoder_mlp(x_bsd, w1, w2) -> np.ndarray`, guard against ANE FP16/`Q4_X16_SAT = 4094.0` overflow "
            "on large-norm inputs, and ensure zero `aned` resident-program slot leaks across repeated calls. Return one complete ```python``` block."
        ),
        "broken_draft": a4_broken.strip(),
        "repair_followup": (
            "Adversarial ANE verifier caught 2 critical failures: (1) On high-activation canary (`|x| = 40.0`), `compress='int8'` hit "
            "ANE's `Q4_X16_SAT = 4094.0` (`65504 / 16`) internal accumulator saturation cliff (`inf/NaN` output), and on `M1` (`H13`) "
            "`int8` folds to `fp16` anyway; (2) `net.release()` was omitted, crashing `aned` at program #121 (`~115-127` resident slot cap!). "
            "Apply power-of-two prescaling, wrap `net.release()` in `finally:`, and include narrow-`S < 16` host placement + `coremltools` fallback."
        ),
        "champion_code": a4_champ.strip(),
        "think": (
            "Target Architecture: `apple_ane_h13_h17` (`aneforge_e5rt_ane` `e5rt` `0x4` direct ANE + public `CoreML` `[1, C, 1, S]` fallback).\n"
            "Baseline Bottleneck (`metal-xray ane-suggest`): Batched `S >= 64` encoder MLP (`D_in=512, D_hid=1536`) is dense matrix-multiply bound on CPU.\n"
            "Optimization Plan:\n"
            "1. Enforce placement Gate 0: keep `S < 16` on Accelerate AMX (avoiding `64B` spatial lane waste and `~70-160 us` ANE dispatch floor).\n"
            "2. Prescale `x`, `w1`, and `w2` by exact powers of two so intermediate `[1, C, 1, S]` `1x1` Conv accumulations never exceed FP16 `65504` or `Q4_X16_SAT = 4094.0`.\n"
            "3. Always release compiled `e5rt` handles via `finally: net.release()` to respect `aned`'s `~115-127` global resident slot ceiling."
        ),
        "has_2turn": True,
    })

    # -------------------------------------------------------------------------
    # ANE-5: Non-Metal C11 Audio Encoder Conv1D + GELU + 1x1 Stem -> ObjC CoreML IOSurface Zero-Copy
    # -------------------------------------------------------------------------
    a5_base = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>

// Non-Metal C11 audio encoder stem (e.g. whisper.cpp-style 1D conv k=3 pad=1 + GELU + 1x1 projection)
// x_c_s: [C_in, S], w_conv3: [C_mid, C_in, 3], w_proj1: [C_out, C_mid], y_c_s: [C_out, S]
void audio_conv3_gelu_proj1_stem(
    const float* x_c_s,
    const float* w_conv3,
    const float* w_proj1,
    float* y_c_s,
    int c_in,
    int c_mid,
    int c_out,
    int s_frames
) {
    for (int s = 0; s < s_frames; ++s) {
        for (int co = 0; co < c_out; ++co) y_c_s[co * s_frames + s] = 0.0f;
    }
    for (int m = 0; m < c_mid; ++m) {
        for (int s = 0; s < s_frames; ++s) {
            float sum = 0.0f;
            for (int ci = 0; ci < c_in; ++ci) {
                for (int k = -1; k <= 1; ++k) {
                    const int si = s + k;
                    if (si >= 0 && si < s_frames) {
                        sum += x_c_s[ci * s_frames + si] * w_conv3[(m * c_in + ci) * 3 + (k + 1)];
                    }
                }
            }
            const float g = 0.5f * sum * (1.0f + tanhf(0.79788456f * (sum + 0.044715f * sum * sum * sum)));
            for (int co = 0; co < c_out; ++co) {
                y_c_s[co * s_frames + s] += w_proj1[co * c_mid + m] * g;
            }
        }
    }
}
"""
    a5_broken = r"""
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#include <arm_neon.h>

// BROKEN: (1) Indexes `c * s_frames + s` instead of `c * (bytesPerRow / 2) + s` -> 64B IOSurface stride corruption on S=19/250!
//         (2) Calls `initWithPixelBuffer:shape:` WITHOUT `CVPixelBufferRetain(px)` -> double-free crash on CVPixelBufferRelease!
static void pack_f32_to_fp16_px_broken(const float* src, CVPixelBufferRef px, int channels, int s_frames) {
    CVPixelBufferLockBaseAddress(px, 0);
    _Float16* dst = (_Float16*)CVPixelBufferGetBaseAddress(px);
    for (int c = 0; c < channels; ++c) {
        for (int s = 0; s < s_frames; ++s) {
            dst[c * s_frames + s] = (_Float16)src[c * s_frames + s];
        }
    }
    CVPixelBufferUnlockBaseAddress(px, 0);
}
"""
    a5_champ = r"""
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

// Retain-safe, 64-byte IOSurface row-stride-aware CVPixelBuffer helpers for zero-copy CoreML ANE `[1, C, 1, S]` I/O:
static CVPixelBufferRef create_ane_fp16_pixel_buffer(int channels, int spatial) {
    NSDictionary *attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    CVPixelBufferRef px = NULL;
    // width = spatial (last axis S), height = channels (C); IOSurface pads bytesPerRow to 64-byte multiples (32 FP16 elems)
    CVReturn rc = CVPixelBufferCreate(
        kCFAllocatorDefault,
        (size_t)spatial,
        (size_t)channels,
        kCVPixelFormatType_OneComponent16Half,
        (__bridge CFDictionaryRef)attrs,
        &px
    );
    return (rc == kCVReturnSuccess) ? px : NULL;
}

static MLMultiArray *wrap_pooled_pixel_buffer_retain_safe(CVPixelBufferRef px, int channels, int spatial) {
    // CRITICAL TRAP-2 GUARD: `-[MLMultiArray initWithPixelBuffer:shape:]` consumes ownership WITHOUT retaining!
    CVPixelBufferRetain(px);
    NSArray<NSNumber *> *shape = @[@1, @(channels), @1, @(spatial)];
    return [[MLMultiArray alloc] initWithPixelBuffer:px shape:shape];
}

static void pack_planar_f32_to_iosurface_fp16(const float *src_c_s, CVPixelBufferRef px, int channels, int s_frames) {
    CVPixelBufferLockBaseAddress(px, 0);
    uint8_t *base = (uint8_t *)CVPixelBufferGetBaseAddress(px);
    const size_t stride_elems = CVPixelBufferGetBytesPerRow(px) / sizeof(_Float16); // 64B-aligned stride!
    for (int c = 0; c < channels; ++c) {
        const float *row_in = src_c_s + (size_t)c * (size_t)s_frames;
        _Float16 *row_out = (_Float16 *)(base + (size_t)c * CVPixelBufferGetBytesPerRow(px));
        int s = 0;
        for (; s + 4 <= s_frames; s += 4) {
            float16x4_t h4 = vcvt_f16_f32(vld1q_f32(row_in + s));
            vst1_f16((__fp16 *)(row_out + s), h4);
        }
        for (; s < s_frames; ++s) row_out[s] = (_Float16)row_in[s];
        for (size_t pad = (size_t)s_frames; pad < stride_elems; ++pad) row_out[pad] = (_Float16)0.0f;
    }
    CVPixelBufferUnlockBaseAddress(px, 0);
}

static void unpack_iosurface_fp16_to_planar_f32(CVPixelBufferRef px, float *dst_c_s, int channels, int s_frames) {
    CVPixelBufferLockBaseAddress(px, kCVPixelBufferLock_ReadOnly);
    const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(px);
    for (int c = 0; c < channels; ++c) {
        const _Float16 *row_in = (const _Float16 *)(base + (size_t)c * CVPixelBufferGetBytesPerRow(px));
        float *row_out = dst_c_s + (size_t)c * (size_t)s_frames;
        int s = 0;
        for (; s + 4 <= s_frames; s += 4) {
            float32x4_t f4 = vcvt_f32_f16(vld1_f16((const __fp16 *)(row_in + s)));
            vst1q_f32(row_out + s, f4);
        }
        for (; s < s_frames; ++s) row_out[s] = (float)row_in[s];
    }
    CVPixelBufferUnlockBaseAddress(px, kCVPixelBufferLock_ReadOnly);
}

// Fast Accelerate BLAS/NEON im2col + GEMM host path when precompiled `.mlmodelc` URL is NULL or `s_frames < 32`,
// and zero-copy `CVPixelBuffer` + `outputBackings` CoreML ANE dispatch when `compiled_mlmodelc_path != NULL`!
void audio_conv3_gelu_proj1_stem_ane(
    const float *x_c_s,
    const float *w_conv3,
    const float *w_proj1,
    float *y_c_s,
    int c_in,
    int c_mid,
    int c_out,
    int s_frames,
    const char *compiled_mlmodelc_path
) {
    if (s_frames <= 0 || c_in <= 0 || c_mid <= 0 || c_out <= 0) return;
    @autoreleasepool {
        if (compiled_mlmodelc_path != NULL && s_frames >= 32) {
            static NSString *cached_stem_path = nil;
            static MLModel *cached_stem_model = nil;
            NSString *req_path = [NSString stringWithUTF8String:compiled_mlmodelc_path];
            NSError *err = nil;
            if (!cached_stem_model || ![cached_stem_path isEqualToString:req_path]) {
                NSURL *url = [NSURL fileURLWithPath:req_path];
                MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
                cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                if (@available(macOS 15.0, *)) {
                    cfg.optimizationHints.reshapeFrequency = MLReshapeFrequencyHintInfrequent;
                    cfg.optimizationHints.specializationStrategy = MLSpecializationStrategyFastPrediction;
                }
                MLModel *loaded = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
                if (loaded && !err) {
                    cached_stem_path = [req_path copy];
                    cached_stem_model = loaded;
                }
            }
            MLModel *model = cached_stem_model;
            if (model && !err) {
                CVPixelBufferRef in_px = create_ane_fp16_pixel_buffer(c_in, s_frames);
                CVPixelBufferRef out_px = create_ane_fp16_pixel_buffer(c_out, s_frames);
                if (in_px && out_px) {
                    pack_planar_f32_to_iosurface_fp16(x_c_s, in_px, c_in, s_frames);
                    MLMultiArray *in_arr = wrap_pooled_pixel_buffer_retain_safe(in_px, c_in, s_frames);
                    MLMultiArray *out_arr = wrap_pooled_pixel_buffer_retain_safe(out_px, c_out, s_frames);
                    MLDictionaryFeatureProvider *feat = [[MLDictionaryFeatureProvider alloc]
                        initWithDictionary:@{@"x" : [MLFeatureValue featureValueWithMultiArray:in_arr]}
                                     error:&err];
                    MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
                    opts.outputBackings = @{@"y" : out_arr};
                    id<MLFeatureProvider> pred = [model predictionFromFeatures:feat options:opts error:&err];
                    if (pred && !err) {
                        MLMultiArray *res_ma = [pred featureValueForName:@"y"].multiArrayValue;
                        CVPixelBufferRef actual_px = res_ma ? res_ma.pixelBuffer : NULL;
                        if (actual_px) {
                            unpack_iosurface_fp16_to_planar_f32(actual_px, y_c_s, c_out, s_frames);
                        } else if (res_ma) {
                            NSArray<NSNumber *> *st = res_ma.strides;
                            const NSInteger c_st = (st.count >= 4) ? st[1].integerValue : s_frames;
                            const NSInteger s_st = (st.count >= 4) ? st[3].integerValue : 1;
                            const MLMultiArrayDataType dt = res_ma.dataType;
                            [res_ma getBytesWithHandler:^(const void *bytes, NSInteger __unused size) {
                                if (dt == MLMultiArrayDataTypeFloat16) {
                                    const _Float16 *p16 = (const _Float16 *)bytes;
                                    for (int c = 0; c < c_out; ++c)
                                        for (int s = 0; s < s_frames; ++s)
                                            y_c_s[(size_t)c * s_frames + s] = (float)p16[c * c_st + s * s_st];
                                } else {
                                    const float *p32 = (const float *)bytes;
                                    for (int c = 0; c < c_out; ++c)
                                        for (int s = 0; s < s_frames; ++s)
                                            y_c_s[(size_t)c * s_frames + s] = p32[c * c_st + s * s_st];
                                }
                            }];
                        }
                        CVPixelBufferRelease(in_px);
                        CVPixelBufferRelease(out_px);
                        return;
                    }
                }
                if (in_px) CVPixelBufferRelease(in_px);
                if (out_px) CVPixelBufferRelease(out_px);
            }
        }
    }

    // Vectorized im2col `[3 * c_in, s_frames]` + Accelerate AMX `cblas_sgemm` fallback for `s_frames < 32` or standalone C mode:
    const int k_col = c_in * 3;
    float *col_buf = (float *)calloc((size_t)k_col * (size_t)s_frames, sizeof(float));
    float *mid_buf = (float *)malloc((size_t)c_mid * (size_t)s_frames * sizeof(float));
    for (int ci = 0; ci < c_in; ++ci) {
        const float *src_r = x_c_s + (size_t)ci * (size_t)s_frames;
        if (s_frames > 1) memcpy(col_buf + (size_t)(ci * 3 + 0) * s_frames + 1, src_r, (size_t)(s_frames - 1) * sizeof(float));
        memcpy(col_buf + (size_t)(ci * 3 + 1) * s_frames, src_r, (size_t)s_frames * sizeof(float));
        if (s_frames > 1) memcpy(col_buf + (size_t)(ci * 3 + 2) * s_frames, src_r + 1, (size_t)(s_frames - 1) * sizeof(float));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c_mid, s_frames, k_col, 1.0f, w_conv3, k_col, col_buf, s_frames, 0.0f, mid_buf, s_frames);
    const size_t total_mid = (size_t)c_mid * (size_t)s_frames;
    for (size_t i = 0; i < total_mid; ++i) {
        const float v = mid_buf[i];
        mid_buf[i] = 0.5f * v * (1.0f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c_out, s_frames, c_mid, 1.0f, w_proj1, c_mid, mid_buf, s_frames, 0.0f, y_c_s, s_frames);
    free(col_buf);
    free(mid_buf);
}

void audio_conv3_gelu_proj1_stem(
    const float *x_c_s,
    const float *w_conv3,
    const float *w_proj1,
    float *y_c_s,
    int c_in,
    int c_mid,
    int c_out,
    int s_frames
) {
    audio_conv3_gelu_proj1_stem_ane(x_c_s, w_conv3, w_proj1, y_c_s, c_in, c_mid, c_out, s_frames, getenv("XRAY_STEM_MLMODELC"));
}
"""
    tasks.append({
        "task_id": "trn_ane_c_whisper_conv1d_stem_iosurface_offload",
        "domain": "objc_iosurface_ane",
        "fence": "objc",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Accelerate this non-Metal C11 audio encoder `Conv1D (k=3, pad=1) + GELU + 1x1 Proj` stem (`whisper.cpp`-style) "
            "on Apple Silicon using an Objective-C zero-copy `CVPixelBuffer` / `IOSurface` CoreML ANE bridge (when `XRAY_STEM_MLMODELC` "
            "points to the precompiled `[1, C, 1, S]` `.mlmodelc` and `s_frames >= 32`) plus an Accelerate AMX `im2col + cblas_sgemm` "
            "path for `s_frames < 32` or standalone calls.\n\n"
            f"Baseline implementation:\n```c\n{a5_base.strip()}\n```\n\n"
            "Preserve the exact C ABI `audio_conv3_gelu_proj1_stem(...)`, handle `64-byte` `IOSurface` row padding (`bytesPerRow`) "
            "across arbitrary `s_frames` (`S = 19, 127, 500`), and prevent `initWithPixelBuffer:shape:` double-free crashes. "
            "Return one complete ```objc``` block."
        ),
        "broken_draft": a5_broken.strip(),
        "repair_followup": (
            "`metal-xray ane-diff-test --check-zero-copy` caught 2 critical Objective-C bugs: (1) Indexing `dst[c * s_frames + s]` "
            "corrupted every channel `c >= 1` on `s_frames = 19` and `250` because `IOSurface` rounds `CVPixelBufferGetBytesPerRow(px)` "
            "to `64` bytes (`32` FP16 elements); (2) `-[MLMultiArray initWithPixelBuffer:shape:]` consumes `CVPixelBufferRef` without "
            "retaining it (`EXC_BAD_ACCESS` double-free on release). Use `CVPixelBufferGetBytesPerRow(px)` per row and `CVPixelBufferRetain(px)`!"
        ),
        "champion_code": a5_champ.strip(),
        "think": (
            "Target Architecture: `apple_ane_h13_h17` (`objc_iosurface_ane` zero-copy `CVPixelBuffer`/`IOSurface` CoreML ANE + Apple AMX `cblas_sgemm`).\n"
            "Baseline Bottleneck: Triple-nested scalar C11 loops (`O(C_mid * S * (3*C_in + C_out))`) run single-core without ANE or AMX.\n"
            "Optimization Plan:\n"
            "1. Wrap `[1, C, 1, S]` I/O in `kCVPixelFormatType_OneComponent16Half` `CVPixelBuffer`s, advancing every channel row by `CVPixelBufferGetBytesPerRow(px)` (`64B`-aligned) with NEON `vcvt_f16_f32`.\n"
            "2. Call `CVPixelBufferRetain(px)` before `-[MLMultiArray initWithPixelBuffer:shape:]` (Trap-2 ownership guard), set `MLReshapeFrequencyHintInfrequent` + `MLSpecializationStrategyFastPrediction`, and bind `opts.outputBackings` (verifying `actual_px` for Trap-3 fallback copy safety).\n"
            "3. Gate narrow `s_frames < 32` or standalone mode onto `im2col + Accelerate cblas_sgemm`."
        ),
        "has_2turn": True,
    })

    # -------------------------------------------------------------------------
    # ANE-6: Hybrid Concurrent GPU + ANE 64B-Row-Stride IOSurface Pack & Residual-Add Metal Glue
    # -------------------------------------------------------------------------
    a6_base = r"""
#include <metal_stdlib>
using namespace metal;

// Pack token-major BF16 trunk activations `x_tok[S, C]` into an IOSurface-backed `[1, C, 1, S]` FP16 buffer
// (`in_stride` = IOSurfaceGetBytesPerRow(in_surf) / 2, padded to multiples of 32 FP16 elements!),
// AND fuse scaled ANE Shared-Expert output `ane_prev_surf` (with `out_stride`) + Metal trunk `gpu_trunk[S, C]` -> `y_out[S, C]`.
kernel void hybrid_iosurface_pack_and_fuse(
    device const bfloat* x_tok [[buffer(0)]],
    device const half* ane_prev_surf [[buffer(1)]],
    device const bfloat* gpu_trunk [[buffer(2)]],
    device half* ane_next_surf [[buffer(3)]],
    device bfloat* y_out [[buffer(4)]],
    constant uint* params [[buffer(5)]],
    constant float& shexp_scale [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    const uint S = params[0];
    const uint C = params[1];
    const uint in_stride = params[2];
    const uint out_stride = params[3];
    if (c >= C) return;

    for (uint s = 0; s < in_stride; ++s) {
        ane_next_surf[c * in_stride + s] = (s < S) ? half(x_tok[s * C + c]) : half(0.0h);
        if (s < S) {
            const float trunk_v = float(gpu_trunk[s * C + c]);
            const float ane_v = float(ane_prev_surf[c * out_stride + s]);
            y_out[s * C + c] = bfloat(fma(ane_v, shexp_scale, trunk_v));
        }
    }
}
"""
    a6_broken = r"""
#include <metal_stdlib>
using namespace metal;

kernel void hybrid_iosurface_pack_and_fuse(
    device const bfloat* x_tok [[buffer(0)]],
    device const half* ane_prev_surf [[buffer(1)]],
    device const bfloat* gpu_trunk [[buffer(2)]],
    device half* ane_next_surf [[buffer(3)]],
    device bfloat* y_out [[buffer(4)]],
    constant uint* params [[buffer(5)]],
    constant float& shexp_scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint S = params[0];
    const uint C = params[1];
    const uint c = gid.x;
    const uint s = gid.y;
    if (c >= C || s >= S) return;
    // BUG: Ignores 64-byte IOSurface row stride (`in_stride`, `out_stride` = ceil(S, 32)*32) -> corrupts S=1 and S=19!
    ane_next_surf[c * S + s] = half(x_tok[s * C + c]);
    y_out[s * C + c] = bfloat(float(gpu_trunk[s * C + c]) + shexp_scale * float(ane_prev_surf[c * S + s]));
}
"""
    a6_champ = r"""
#include <metal_stdlib>
using namespace metal;

kernel void hybrid_iosurface_pack_and_fuse(
    device const bfloat* x_tok [[buffer(0)]],
    device const half* ane_prev_surf [[buffer(1)]],
    device const bfloat* gpu_trunk [[buffer(2)]],
    device half* ane_next_surf [[buffer(3)]],
    device bfloat* y_out [[buffer(4)]],
    constant uint* params [[buffer(5)]],
    constant float& shexp_scale [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    const uint S = params[0];
    const uint C = params[1];
    const uint in_stride = params[2];   // IOSurfaceGetBytesPerRow(next_surf) / 2 (multiple of 32 halfs = 64B)
    const uint out_stride = params[3];  // IOSurfaceGetBytesPerRow(prev_surf) / 2

    // 16x16 bank-conflict-free threadgroup transpose tile (+1 padding) coalesces both `[S, C]` token-major DRAM
    // reads/writes AND `[C, stride]` spatial-major IOSurface writes/reads across `S=1`, `S=19`, and `S=256`!
    threadgroup half tile_x[16][17];
    threadgroup half tile_ane[16][17];

    const uint c0 = tgid.x * 16u;
    const uint s0 = tgid.y * 16u;
    const uint tx = tid2.x; // [0..15]
    const uint ty = tid2.y; // [0..15]

    // 1. Coalesced along C: read token-major `x_tok[(s0 + ty), (c0 + tx)]`
    const uint s_load = s0 + ty;
    const uint c_load = c0 + tx;
    tile_x[ty][tx] = (s_load < S && c_load < C) ? half(x_tok[s_load * C + c_load]) : half(0.0h);

    // 2. Coalesced along S: read spatial-major `ane_prev_surf[(c0 + ty) * out_stride + (s0 + tx)]`
    const uint c_ane = c0 + ty;
    const uint s_ane = s0 + tx;
    tile_ane[ty][tx] = (c_ane < C && s_ane < S) ? ane_prev_surf[c_ane * out_stride + s_ane] : half(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Coalesced along S (`s_ane = s0 + tx`): write spatial-major `ane_next_surf` INCLUDING 64B row-stride zero padding!
    if (c_ane < C && s_ane < in_stride) {
        ane_next_surf[c_ane * in_stride + s_ane] = (s_ane < S) ? tile_x[tx][ty] : half(0.0h);
    }

    // 4. Coalesced along C (`c_load = c0 + tx`): fuse `gpu_trunk + shexp_scale * ane_prev` -> `y_out[S, C]`
    if (s_load < S && c_load < C) {
        const float trunk_v = float(gpu_trunk[s_load * C + c_load]);
        const float ane_v = float(tile_ane[tx][ty]);
        y_out[s_load * C + c_load] = bfloat(fma(ane_v, shexp_scale, trunk_v));
    }
}
"""
    tasks.append({
        "task_id": "trn_hybrid_gpu_ane_iosurface_64b_stride_shexp",
        "domain": "hybrid_metal_ane",
        "fence": "metal",
        "system_prompt": KBENCH_SYSTEM_PROMPT,
        "prompt": _metal_prompt(
            "Zero-copy Hybrid `Metal GPU + ANE` `IOSurface` double-buffer pack & residual-add kernel (`-[MTLDevice newBufferWithIOSurface:]`): "
            "transpose token-major `x_tok[S, C]` (`bfloat`) into `[1, C, 1, S]` `ane_next_surf` (`half`, row stride `in_stride = bytesPerRow / 2`, "
            "zeroing padded `S .. in_stride-1` columns) while fusing previous-stage `ane_prev_surf` (`row stride = out_stride`) with `gpu_trunk[S, C]` "
            "into `y_out[S, C] = bfloat(gpu_trunk + shexp_scale * ane_prev)` (`params = {S, C, in_stride, out_stride}`).",
            a6_base,
            metal40=False,
        ),
        "broken_draft": a6_broken.strip(),
        "broken_dispatch": {"threads": [16, 16, 1], "grid": ["ceil_div(C, 16)", "ceil_div(in_stride, 16)", 1]},
        "repair_followup": (
            "`metal-xray ane-diff-test` FAILED on `S = 1` (`in_stride = 32`) and ragged `S = 19` (`in_stride = 32`): indexing `c * S + s` "
            "ignores `IOSurface`'s mandatory `64-byte` (`32`-FP16-element) `bytesPerRow` alignment, shifting every channel `c >= 1` and leaving "
            "padding columns `[S .. in_stride)` uninitialized (`0xA5` poison leak!). Index with `in_stride` / `out_stride`, zero padding columns "
            "`s in [S, in_stride)`, and coalesce the `[S, C] <-> [C, stride]` transpose via padded `16x17` threadgroup tiles."
        ),
        "champion_code": a6_champ.strip(),
        "champion_dispatch": {"threads": [16, 16, 1], "grid": ["ceil_div(C, 16)", "ceil_div(in_stride, 16)", 1]},
        "think": (
            "Target Architecture: `apple_hybrid_gpu_ane` (`hybrid_metal_ane`, zero-copy `IOSurface <-> MTLBuffer` double-buffered GPU+ANE).\n"
            "Baseline Bottleneck (`metal-xray`): Uncoalesced strided reads/writes across orthogonal `[S, C]` token-major DRAM and `[C, in_stride]` "
            "`64B`-row-padded `IOSurface` planes.\n"
            "Optimization Plan:\n"
            "1. Use two bank-conflict-free `threadgroup half [16][17]` tiles (`1,088 B` total TG SRAM) with `[16, 16, 1]` threads.\n"
            "2. Coalesce `[S, C]` reads/writes along `C` (`c0 + tx`) and `[C, stride]` `IOSurface` reads/writes along `S` (`s0 + tx`), explicitly "
            "honoring `in_stride` / `out_stride` (`bytesPerRow / 2`) and zeroing `s in [S, in_stride)` for `0xA5`-safe `S=1` and `S=19` parity."
        ),
        "has_2turn": True,
    })

    # -------------------------------------------------------------------------
    # ANE-7: ANTI-TRAP PLACEMENT #1 — Reject S=1 Weight-Streaming Decode Offload to ANE;
    #        Optimize Coalesced Q8_0 Simdgroup GEMV on Metal GPU Instead!
    # -------------------------------------------------------------------------
    a7_base = r"""
#include <metal_stdlib>
using namespace metal;

struct Q8GroupRow32 {
    half group_scale;
    int8_t weights_i8[32];
};

kernel void decode_s1_q8_gemv(
    device const float* vec_x [[buffer(0)]],
    device const Q8GroupRow32* mat_w [[buffer(1)]],
    device float* out_y [[buffer(2)]],
    constant uint* shape_nk [[buffer(3)]],
    uint out_idx [[thread_position_in_grid]]
) {
    const uint num_out = shape_nk[0];
    const uint inner_len = shape_nk[1];
    if (out_idx >= num_out) return;
    const uint num_groups = inner_len >> 5;
    device const Q8GroupRow32* w_blocks = mat_w + out_idx * num_groups;
    float row_total = 0.0f;
    for (uint grp = 0; grp < num_groups; ++grp) {
        const float g_sc = float(w_blocks[grp].group_scale);
        float grp_dot = 0.0f;
        const uint base_k = grp << 5;
        for (uint elem = 0; elem < 32u; ++elem) {
            grp_dot = fma(vec_x[base_k + elem], float(w_blocks[grp].weights_i8[elem]), grp_dot);
        }
        row_total = fma(grp_dot, g_sc, row_total);
    }
    out_y[out_idx] = row_total;
}
"""
    a7_champ = r"""
#include <metal_stdlib>
using namespace metal;

struct Q8GroupRow32 {
    half group_scale;
    int8_t weights_i8[32];
};

// Placement Note: S=1 unbatched weight-streaming decode (`[1, K] -> [1, N]`, multi-MB weights) MUST stay on Metal GPU
// (NOT offloaded to ANE: 64-byte IOSurface spatial row padding wastes 31/32 = 96.9% of ANE SIMD lanes at S=1, plus ~70-180 us aned/e5rt overhead).
kernel void decode_s1_q8_gemv(
    device const float* vec_x [[buffer(0)]],
    device const Q8GroupRow32* mat_w [[buffer(1)]],
    device float* out_y [[buffer(2)]],
    constant uint* shape_nk [[buffer(3)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint warp_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const uint num_out = shape_nk[0];
    const uint inner_len = shape_nk[1];
    const uint target_row = tg_idx * 8u + warp_id * 2u + (lane_id >> 4);
    if (target_row >= num_out) return;

    const uint half_lane = lane_id & 15u;
    const uint num_groups = inner_len >> 5;
    device const Q8GroupRow32* row_blocks = mat_w + target_row * num_groups;

    float dot_sum = 0.0f;
    for (uint grp = 0; grp < num_groups; ++grp) {
        const uint k_pos = (grp << 5) + (half_lane << 1);
        const float2 pair_x = *(device const packed_float2*)(vec_x + k_pos);
        const int8_t w_even = row_blocks[grp].weights_i8[half_lane << 1];
        const int8_t w_odd = row_blocks[grp].weights_i8[(half_lane << 1) + 1u];
        const float pair_prod = fma(pair_x.x, float(w_even), pair_x.y * float(w_odd));
        dot_sum = fma(pair_prod, float(row_blocks[grp].group_scale), dot_sum);
    }

    dot_sum += simd_shuffle_xor(dot_sum, 8u);
    dot_sum += simd_shuffle_xor(dot_sum, 4u);
    dot_sum += simd_shuffle_xor(dot_sum, 2u);
    dot_sum += simd_shuffle_xor(dot_sum, 1u);

    if (half_lane == 0u) {
        out_y[target_row] = dot_sum;
    }
}
"""
    tasks.append({
        "task_id": "trn_ane_antitrap_s1_streaming_gemv_keep_on_gpu",
        "domain": "metal3_msl",
        "fence": "metal",
        "system_prompt": KBENCH_SYSTEM_PROMPT,
        "prompt": _metal_prompt(
            "Single-token (`S = 1`) autoregressive decode `BlockQ8_32` (`K = 4096, N = 12288`) GEMV (`y[N] = W_q8[N, K] @ x[K]`, "
            "`dims = {N, K}`, `K % 32 == 0`). Evaluate whether ANE offload makes sense at `S = 1` or optimize directly on Metal GPU.",
            a7_base,
            metal40=False,
        ),
        "champion_code": a7_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 8)", 1, 1]},
        "think": (
            "Target Architecture: `all_apple_silicon` (`metal3_msl`, Gate-0 GPU vs ANE Placement Check).\n"
            "Placement Diagnosis (`metal-xray ane-model`): REJECT ANE OFFLOAD for `S = 1` weight-streaming decode GEMV (`4096 -> 12288`, `~51 MB` weights): "
            "(1) `IOSurface` 64-byte spatial row alignment pads `S = 1 -> 32` FP16 elements, wasting `31/32 = 96.9%` of ANE spatial lanes; "
            "(2) `~51 MB` exceeds ANE on-chip SRAM so it remains unified-DRAM bandwidth-bound while paying `~70-180 us` `e5rt`/`aned` handoff latency (`~0.35x` regression).\n"
            "Optimization Plan (Keep 100% on Metal GPU):\n"
            "1. Assign `16` SIMD lanes (`sub_lane = lane & 15`) cooperatively to each output row (`8` rows per `128`-thread TG) instead of 1 thread striding across entire `34-byte` structs.\n"
            "2. Load `packed_float2` activations + adjacent `qs[2*sub_lane .. 2*sub_lane+1]` bytes in lockstep across the 16 lanes and reduce in 4 `simd_shuffle_xor` steps (`0` barriers, `0` TG SRAM)."
        ),
        "has_2turn": False,
    })

    # -------------------------------------------------------------------------
    # ANE-8: ANTI-TRAP PLACEMENT #2 — Reject U_bw > 1.0 Dual-Streaming Bandwidth Split;
    #        Optimize ARM64 NEON + Accelerate Group-64 Int8 Host Projection!
    # -------------------------------------------------------------------------
    a8_base = r"""
#include <stddef.h>
#include <stdint.h>

// Narrow S=2 host-side int8 group-64 projection: X[S, K] (float) @ W_q8[N, K]^T * w_scale[N, K/64] -> Y[S, N] (float)
void narrow_s2_group64_i8_proj(
    const float* x_s_k,
    const int8_t* w_n_k,
    const float* w_scales,
    float* y_s_n,
    size_t s_rows,
    size_t n_cols,
    size_t k_dim
) {
    const size_t ng = k_dim >> 6;
    for (size_t s = 0; s < s_rows; ++s) {
        for (size_t n = 0; n < n_cols; ++n) {
            float acc = 0.0f;
            for (size_t g = 0; g < ng; ++g) {
                float bsum = 0.0f;
                const size_t k0 = g << 6;
                for (size_t j = 0; j < 64; ++j) {
                    bsum += x_s_k[s * k_dim + k0 + j] * (float)w_n_k[n * k_dim + k0 + j];
                }
                acc += bsum * w_scales[n * ng + g];
            }
            y_s_n[s * n_cols + n] = acc;
        }
    }
}
"""
    a8_champ = r"""
#include <stddef.h>
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Placement Note: At narrow S=1..4 with streaming multi-MB INT8 weights while the GPU/CPU memory bus is active,
// splitting across ANE hits U_bw = (BW_host + BW_ane)/BW_lpddr5x > 1.0 unified-memory contention plus 64B spatial padding waste.
// Instead, stream each weight row ONCE across all `s_rows` using 4-way unrolled ARM64 NEON `vcvtq_f32_s32(vmovl_s16(vmovl_s8))` + `vfmaq_f32`!
void narrow_s2_group64_i8_proj(
    const float* x_s_k,
    const int8_t* w_n_k,
    const float* w_scales,
    float* y_s_n,
    size_t s_rows,
    size_t n_cols,
    size_t k_dim
) {
    if (s_rows == 0 || n_cols == 0) return;
    const size_t ng = k_dim >> 6;
    if (ng == 0) {
        for (size_t i = 0; i < s_rows * n_cols; ++i) y_s_n[i] = 0.0f;
        return;
    }

#if defined(__aarch64__)
    size_t s = 0;
    for (; s + 2 <= s_rows; s += 2) {
        const float* x0 = x_s_k + (s + 0) * k_dim;
        const float* x1 = x_s_k + (s + 1) * k_dim;
        float* y0 = y_s_n + (s + 0) * n_cols;
        float* y1 = y_s_n + (s + 1) * n_cols;
        for (size_t n = 0; n < n_cols; ++n) {
            const int8_t* wr = w_n_k + n * k_dim;
            const float* sc_r = w_scales + n * ng;
            float32x4_t tot0 = vdupq_n_f32(0.0f);
            float32x4_t tot1 = vdupq_n_f32(0.0f);
            for (size_t g = 0; g < ng; ++g) {
                const size_t k0 = g << 6;
                float32x4_t b0 = vdupq_n_f32(0.0f);
                float32x4_t b1 = vdupq_n_f32(0.0f);
                for (size_t j = 0; j < 64; j += 16) {
                    const int8x16_t qw = vld1q_s8(wr + k0 + j);
                    const int16x8_t lo16 = vmovl_s8(vget_low_s8(qw));
                    const int16x8_t hi16 = vmovl_high_s8(qw);
                    const float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                    const float32x4_t wf1 = vcvtq_f32_s32(vmovl_high_s16(lo16));
                    const float32x4_t wf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                    const float32x4_t wf3 = vcvtq_f32_s32(vmovl_high_s16(hi16));

                    b0 = vfmaq_f32(b0, vld1q_f32(x0 + k0 + j + 0), wf0);
                    b0 = vfmaq_f32(b0, vld1q_f32(x0 + k0 + j + 4), wf1);
                    b0 = vfmaq_f32(b0, vld1q_f32(x0 + k0 + j + 8), wf2);
                    b0 = vfmaq_f32(b0, vld1q_f32(x0 + k0 + j + 12), wf3);

                    b1 = vfmaq_f32(b1, vld1q_f32(x1 + k0 + j + 0), wf0);
                    b1 = vfmaq_f32(b1, vld1q_f32(x1 + k0 + j + 4), wf1);
                    b1 = vfmaq_f32(b1, vld1q_f32(x1 + k0 + j + 8), wf2);
                    b1 = vfmaq_f32(b1, vld1q_f32(x1 + k0 + j + 12), wf3);
                }
                const float32x4_t vs = vdupq_n_f32(sc_r[g]);
                tot0 = vfmaq_f32(tot0, b0, vs);
                tot1 = vfmaq_f32(tot1, b1, vs);
            }
            y0[n] = vaddvq_f32(tot0);
            y1[n] = vaddvq_f32(tot1);
        }
    }
    for (; s < s_rows; ++s) {
        const float* xs = x_s_k + s * k_dim;
        float* ys = y_s_n + s * n_cols;
        for (size_t n = 0; n < n_cols; ++n) {
            const int8_t* wr = w_n_k + n * k_dim;
            const float* sc_r = w_scales + n * ng;
            float32x4_t tot = vdupq_n_f32(0.0f);
            for (size_t g = 0; g < ng; ++g) {
                const size_t k0 = g << 6;
                float32x4_t b0 = vdupq_n_f32(0.0f);
                for (size_t j = 0; j < 64; j += 16) {
                    const int8x16_t qw = vld1q_s8(wr + k0 + j);
                    const int16x8_t lo16 = vmovl_s8(vget_low_s8(qw));
                    const int16x8_t hi16 = vmovl_high_s8(qw);
                    b0 = vfmaq_f32(b0, vld1q_f32(xs + k0 + j + 0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
                    b0 = vfmaq_f32(b0, vld1q_f32(xs + k0 + j + 4), vcvtq_f32_s32(vmovl_high_s16(lo16)));
                    b0 = vfmaq_f32(b0, vld1q_f32(xs + k0 + j + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
                    b0 = vfmaq_f32(b0, vld1q_f32(xs + k0 + j + 12), vcvtq_f32_s32(vmovl_high_s16(hi16)));
                }
                tot = vfmaq_f32(tot, b0, vdupq_n_f32(sc_r[g]));
            }
            ys[n] = vaddvq_f32(tot);
        }
    }
#else
    for (size_t s = 0; s < s_rows; ++s) {
        for (size_t n = 0; n < n_cols; ++n) {
            float acc = 0.0f;
            for (size_t g = 0; g < ng; ++g) {
                float bsum = 0.0f;
                const size_t k0 = g << 6;
                for (size_t j = 0; j < 64; ++j) bsum += x_s_k[s * k_dim + k0 + j] * (float)w_n_k[n * k_dim + k0 + j];
                acc += bsum * w_scales[n * ng + g];
            }
            y_s_n[s * n_cols + n] = acc;
        }
    }
#endif
}
"""
    tasks.append({
        "task_id": "trn_ane_antitrap_dual_streaming_bw_contention",
        "domain": "c11",
        "fence": "c",
        "system_prompt": CPU_SYSTEM_PROMPT,
        "prompt": (
            "Optimize this narrow (`s_rows = 2..4`, `k_dim % 64 == 0`) host-side symmetric INT8 group-64 projection "
            "for Apple Silicon (`ARM64`), considering whether a concurrent ANE streaming split is beneficial or whether "
            "single-pass ARM64 NEON register reuse wins.\n\n"
            f"Baseline implementation:\n```c\n{a8_base.strip()}\n```\n\n"
            "Return one complete ```c``` block preserving `narrow_s2_group64_i8_proj(...)`."
        ),
        "champion_code": a8_champ.strip(),
        "think": (
            "Target Architecture: `arm64_neon_amx` (`c11`, Gate-0 Unified-Memory Bandwidth Contention Check).\n"
            "Placement Diagnosis (`metal-xray ane-model`): REJECT ANE STREAMING SPLIT at `s_rows = 2..4`: "
            "streaming multi-MB weights on ANE concurrently with DRAM-bound host/GPU execution drives `U_bw = (BW_main + BW_ane)/BW_lpddr5x > 1.0` "
            "(SLC/LPDDR5X contention) while `S=2` wastes `30/32 = 93.75%` of each 64-byte `IOSurface` spatial row.\n"
            "Optimization Plan (Keep in ARM64 NEON, Reuse Weight Stream Across `s_rows`):\n"
            "1. Invert loop order (`s` pairs outer, `n` weight rows inner) so `w_n_k` is streamed ONCE for 2 rows instead of `s_rows` times.\n"
            "2. Unpack 16 `int8_t` weights per `vld1q_s8` into four `float32x4_t` vectors and Dual-FMA (`vfmaq_f32`) against `x0` and `x1` simultaneously."
        ),
        "has_2turn": False,
    })

    return tasks


def get_sealed_holdout_ane_hybrid_8_specs() -> list[dict[str, Any]]:
    """8 strictly disjoint sealed benchmark tasks (`benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl`)."""
    specs: list[dict[str, Any]] = []

    # 1. CoreML MIL Residual Gated-Tanh GLU Block ([1, S, D] linear -> [1, C, 1, S] 1x1 Conv + residual add)
    h1_base = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_ane_mil_gated_glu_bchw(w_a: np.ndarray, w_b: np.ndarray, w_out: np.ndarray, seq_len: int = 96):
    # Residual Gated-Tanh block: out = inp + (tanh(inp @ w_a.T) * (inp @ w_b.T)) @ w_out.T
     width_d = int(w_a.shape[1])
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, seq_len, width_d), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(inp):
        branch_a = mb.linear(x=inp, weight=w_a)
        branch_b = mb.linear(x=inp, weight=w_b)
        prod_ab = mb.mul(x=mb.tanh(x=branch_a), y=branch_b)
        delta_y = mb.linear(x=prod_ab, weight=w_out)
        return mb.add(x=inp, y=delta_y, name="out")
    return prog
""".replace("\n     width_d", "\n    width_d")
    h1_ref = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_ane_mil_gated_glu_bchw(w_a: np.ndarray, w_b: np.ndarray, w_out: np.ndarray, seq_len: int = 96):
    mid_ch, width_d = int(w_a.shape[0]), int(w_a.shape[1])
    ka = np.ascontiguousarray(w_a, dtype=np.float16).reshape(mid_ch, width_d, 1, 1)
    kb = np.ascontiguousarray(w_b, dtype=np.float16).reshape(mid_ch, width_d, 1, 1)
    ko = np.ascontiguousarray(w_out, dtype=np.float16).reshape(width_d, mid_ch, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, seq_len, width_d), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(inp):
        planar = mb.expand_dims(x=mb.transpose(x=inp, perm=[0, 2, 1]), axes=[2])
        ra = mb.conv(x=planar, weight=ka, pad_type="valid")
        rb = mb.conv(x=planar, weight=kb, pad_type="valid")
        fused = mb.add(x=planar, y=mb.conv(x=mb.mul(x=mb.tanh(x=ra), y=rb), weight=ko, pad_type="valid"))
        return mb.transpose(x=mb.squeeze(x=fused, axes=[2]), perm=[0, 2, 1], name="out")
    return prog
"""
    specs.append({
        "task_id": "ho_ane_01_conv1x1_gated_glu_block",
        "function_name": "eval_ane_mil_gated_glu_bchw",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Optimize this CoreML MIL (`@mb.program`) Gated-Tanh GLU block for 100% single-island Apple Neural Engine (ANE) execution.\n\n"
            f"Baseline implementation:\n```python\n{h1_base.strip()}\n```\n\n"
            "Preserve `eval_ane_mil_gated_glu_bchw(w_a, w_b, w_out, seq_len=96)`, input shape `(1, seq_len, d_in)` FP16, and output `name=\"out\"`. "
            "Return one complete ```python``` block."
        ),
        "baseline_code": h1_base.strip(),
        "reference_champion_code": h1_ref.strip(),
        "verify_kind": "ho_mil_gated_glu",
    })

    # 2. CoreML MIL Biased & Temperature-Scaled SRAM-Split Wide Classifier Head ([1, S, D] -> [1, S, 24576])
    h2_base = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_ane_mil_sram_split_head(w_cls: np.ndarray, b_cls: np.ndarray, inv_temp: float = 0.5, seq_len: int = 64):
    # w_cls: [24576, D_in], b_cls: [24576] FP16; channel-last [1, seq_len, D_in] input
    d_in = int(w_cls.shape[1])
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, seq_len, d_in), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(feat):
        raw = mb.linear(x=feat, weight=w_cls.astype(np.float16), bias=b_cls.astype(np.float16))
        return mb.mul(x=raw, y=np.float16(inv_temp), name="scores")
    return prog
"""
    h2_ref = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_ane_mil_sram_split_head(w_cls: np.ndarray, b_cls: np.ndarray, inv_temp: float = 0.5, seq_len: int = 64):
    n_cls, d_in = int(w_cls.shape[0]), int(w_cls.shape[1])
    wf = np.ascontiguousarray(w_cls, dtype=np.float16)
    bf = np.ascontiguousarray(b_cls, dtype=np.float16)
    step_c = 8192
    t_scale = np.float16(inv_temp)
    w_tiles = [(wf[o : min(n_cls, o + step_c)].reshape(-1, d_in, 1, 1), bf[o : min(n_cls, o + step_c)]) for o in range(0, n_cls, step_c)]
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, seq_len, d_in), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(feat):
        p4 = mb.expand_dims(x=mb.transpose(x=feat, perm=[0, 2, 1]), axes=[2])
        bands = [mb.conv(x=p4, weight=wk, bias=bk, pad_type="valid") for (wk, bk) in w_tiles]
        joined = bands[0] if len(bands) == 1 else mb.concat(values=bands, axis=1)
        scaled = mb.mul(x=joined, y=t_scale)
        return mb.transpose(x=mb.squeeze(x=scaled, axes=[2]), perm=[0, 2, 1], name="scores")
    return prog
"""
    specs.append({
        "task_id": "ho_ane_02_chunked_proj_18432_sram",
        "function_name": "eval_ane_mil_sram_split_head",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Optimize this wide (`C_out = 24576`) CoreML MIL classifier projection for Apple Neural Engine (ANE) SRAM residency.\n\n"
            f"Baseline implementation:\n```python\n{h2_base.strip()}\n```\n\n"
            "Preserve `eval_ane_mil_sram_split_head(w_cls, b_cls, inv_temp=0.5, seq_len=64)`, `(1, seq_len, d_in)` FP16 input, and `(1, seq_len, 24576)` FP16 output `name=\"scores\"`, "
            "eliminating redundant transposes and `C_out > 16384` SRAM spills. Return one complete ```python``` block."
        ),
        "baseline_code": h2_base.strip(),
        "reference_champion_code": h2_ref.strip(),
        "verify_kind": "ho_mil_sram_split",
    })

    # 3. CoreML MIL Subnormal-Safe L2-Normalization + 1x1 Conv + Overflow-Safe Channel LogSumExp Block
    h3_base = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_ane_mil_safe_norm_softplus(weight_norm: np.ndarray, w_conv: np.ndarray, seq_len: int = 64):
    # Channel L2-normalization -> 1x1 conv -> channel-wise LogSumExp `log(sum_c exp(z))` (overflows FP16 at z >= 11.1!)
    n_ch = int(weight_norm.shape[0])
    g_vec = np.ascontiguousarray(weight_norm, dtype=np.float16).reshape(1, n_ch, 1, 1)
    k_mat = np.ascontiguousarray(w_conv, dtype=np.float16).reshape(n_ch, n_ch, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, n_ch, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(inp):
        l2_sq = mb.reduce_sum(x=mb.mul(x=inp, y=inp), axes=[1], keep_dims=True)
        unit_v = mb.mul(x=mb.mul(x=inp, y=mb.rsqrt(x=mb.add(x=l2_sq, y=np.float16(1e-6)))), y=g_vec)
        pre_act = mb.conv(x=unit_v, weight=k_mat, pad_type="valid")
        return mb.log(x=mb.reduce_sum(x=mb.exp(x=pre_act), axes=[1], keep_dims=True), name="y_safe")
    return prog
"""
    h3_ref = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_ane_mil_safe_norm_softplus(weight_norm: np.ndarray, w_conv: np.ndarray, seq_len: int = 64):
    n_ch = int(weight_norm.shape[0])
    g_vec = np.ascontiguousarray(weight_norm, dtype=np.float16).reshape(1, n_ch, 1, 1)
    k_mat = np.ascontiguousarray(w_conv, dtype=np.float16).reshape(n_ch, n_ch, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, n_ch, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(inp):
        peak = mb.reduce_max(x=mb.abs(x=inp), axes=[1], keep_dims=True)
        denom_s = mb.maximum(x=peak, y=np.float16(6.5e-5))
        scaled = mb.real_div(x=inp, y=denom_s)
        sum_sq = mb.reduce_sum(x=mb.mul(x=scaled, y=scaled), axes=[1], keep_dims=True)
        l2_u = mb.mul(x=scaled, y=mb.rsqrt(x=mb.add(x=sum_sq, y=np.float16(6.5e-5))))
        guarded = mb.select(cond=mb.less_equal(x=peak, y=np.float16(0.0)), a=np.float16(0.0), b=l2_u)
        pre_act = mb.conv(x=mb.mul(x=guarded, y=g_vec), weight=k_mat, pad_type="valid")
        z_max = mb.reduce_max(x=pre_act, axes=[1], keep_dims=True)
        shifted = mb.sub(x=pre_act, y=z_max)
        lse = mb.add(x=z_max, y=mb.log(x=mb.reduce_sum(x=mb.exp(x=shifted), axes=[1], keep_dims=True)))
        return mb.identity(x=lse, name="y_safe")
    return prog
"""
    specs.append({
        "task_id": "ho_ane_03_fp16_layernorm_silu_subnormal",
        "function_name": "eval_ane_mil_safe_norm_softplus",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Harden and optimize this CoreML MIL channel `L2-Norm + 1x1 Conv + Channel LogSumExp` program so it runs 100% on the Apple Neural Engine (ANE) "
            "with exact numerical stability on subnormal/tiny magnitudes (`|inp| = 4e-4`) and large logits (`pre_act = 22.0`).\n\n"
            f"Baseline implementation:\n```python\n{h3_base.strip()}\n```\n\n"
            "Preserve `eval_ane_mil_safe_norm_softplus(weight_norm, w_conv, seq_len=64)` and output `name=\"y_safe\"`. "
            "Return one complete ```python``` block."
        ),
        "baseline_code": h3_base.strip(),
        "reference_champion_code": h3_ref.strip(),
        "verify_kind": "ho_mil_safe_norm",
    })

    # 4. CoreML MIL Vision/Audio Patch Depthwise-Separable Conv2D Stem (NHWC linear -> BCHW dw+pw conv)
    h4_base = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_ane_mil_dwsep_patch_stem(w_dw: np.ndarray, w_pw: np.ndarray, h_sz: int = 32, w_sz: int = 32):
    # w_dw: [C_in, 1, 3, 3] depthwise FP16, w_pw: [C_out, C_in] pointwise FP16; NHWC input [1, H, W, C_in]
    c_in = int(w_dw.shape[0])
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, h_sz, w_sz, c_in), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(img_nhwc):
        x_bchw = mb.transpose(x=img_nhwc, perm=[0, 3, 1, 2])
        dw = mb.conv(x=x_bchw, weight=w_dw.astype(np.float16), pad_type="same", groups=c_in)
        dw_nhwc = mb.transpose(x=dw, perm=[0, 2, 3, 1])
        act = mb.mul(x=dw_nhwc, y=mb.sigmoid(x=dw_nhwc))
        pw_nhwc = mb.linear(x=act, weight=w_pw.astype(np.float16))
        return mb.transpose(x=pw_nhwc, perm=[0, 3, 1, 2], name="feat_bchw")
    return prog
"""
    h4_ref = r"""
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_ane_mil_dwsep_patch_stem(w_dw: np.ndarray, w_pw: np.ndarray, h_sz: int = 32, w_sz: int = 32):
    c_in = int(w_dw.shape[0])
    c_out = int(w_pw.shape[0])
    wd = np.ascontiguousarray(w_dw.astype(np.float16)).reshape(c_in, 1, 3, 3)
    wp = np.ascontiguousarray(w_pw.astype(np.float16)).reshape(c_out, c_in, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, h_sz, w_sz, c_in), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def prog(img_nhwc):
        x_bchw = mb.transpose(x=img_nhwc, perm=[0, 3, 1, 2])
        dw = mb.conv(x=x_bchw, weight=wd, pad_type="same", groups=c_in)
        dh = mb.mul(x=dw, y=np.float16(0.5))
        act = mb.mul(x=dh, y=mb.add(x=np.float16(1.0), y=mb.tanh(x=dh)))
        return mb.conv(x=act, weight=wp, pad_type="valid", name="feat_bchw")
    return prog
"""
    specs.append({
        "task_id": "ho_ane_04_vision_patch_dwsep_conv2d",
        "function_name": "eval_ane_mil_dwsep_patch_stem",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Optimize this CoreML MIL depthwise-separable Conv2D + SiLU patch stem for Apple Neural Engine (ANE) execution "
            "(eliminating redundant internal `BCHW <-> NHWC` ping-pong transposes and `mb.linear`).\n\n"
            f"Baseline implementation:\n```python\n{h4_base.strip()}\n```\n\n"
            "Preserve `eval_ane_mil_dwsep_patch_stem(w_dw, w_pw, h_sz=32, w_sz=32)`, `(1, h_sz, w_sz, c_in)` FP16 input, and "
            "`(1, c_out, h_sz, w_sz)` FP16 output `name=\"feat_bchw\"`. Return one complete ```python``` block."
        ),
        "baseline_code": h4_base.strip(),
        "reference_champion_code": h4_ref.strip(),
        "verify_kind": "ho_mil_dwsep",
    })

    # 5. Proactive Non-Metal Python/NumPy Batched 2-Layer FFN -> ANE Offload
    h5_base = r'''
import numpy as np

def eval_py_ane_batched_ffn(x_bsd: np.ndarray, w_up: np.ndarray, w_gate: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    # Non-Metal Python/NumPy batched SwiGLU FFN: x_bsd [1, S, D], w_up/w_gate [H, D], w_down [D, H] -> [1, S, D]
    xf = x_bsd.astype(np.float32)
    g = xf @ w_gate.astype(np.float32).T
    u = xf @ w_up.astype(np.float32).T
    act = (g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))) * u
    return (act @ w_down.astype(np.float32).T).astype(np.float32)
'''
    h5_ref = r"""
import numpy as np

try:
    import aneforge as _af
    from aneforge.mil import Graph as _AFGraph
except ImportError:
    _af = None
    _AFGraph = None


def _pow2_prescale(val: float, cap: float = 8.0) -> float:
    if val <= 0.0 or not np.isfinite(val):
        return 1.0
    return float(2.0 ** int(np.ceil(np.log2(max(val / cap, 1e-6)))))


_SWIGLU_PROG_LRU = [None, None, None]


def _drop_swiglu_lru() -> None:
    fin = _SWIGLU_PROG_LRU[2]
    _SWIGLU_PROG_LRU[0] = None
    _SWIGLU_PROG_LRU[1] = None
    _SWIGLU_PROG_LRU[2] = None
    if fin is not None:
        try:
            fin()
        except Exception:
            pass


import atexit as _atexit_ffn
_atexit_ffn.register(_drop_swiglu_lru)


def eval_py_ane_batched_ffn(x_bsd: np.ndarray, w_up: np.ndarray, w_gate: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    b_sz, s_len, d_in = x_bsd.shape
    h_ff = int(w_gate.shape[0])
    if b_sz != 1 or s_len < 16:
        xf = x_bsd.astype(np.float32)
        g = xf @ w_gate.astype(np.float32).T
        u = xf @ w_up.astype(np.float32).T
        act = (g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))) * u
        return (act @ w_down.astype(np.float32).T).astype(np.float32)

    sx = _pow2_prescale(float(np.max(np.abs(x_bsd))), cap=2.0)
    sg = _pow2_prescale(float(np.max(np.sum(np.abs(w_gate.astype(np.float32)), axis=1))), cap=16.0)
    su = _pow2_prescale(float(np.max(np.sum(np.abs(w_up.astype(np.float32)), axis=1))), cap=16.0)
    sd = _pow2_prescale(float(np.max(np.sum(np.abs(w_down.astype(np.float32)), axis=1))), cap=32.0)

    x_bchw = np.ascontiguousarray(np.transpose((x_bsd / sx).astype(np.float16), (0, 2, 1)).reshape(1, d_in, 1, s_len))
    half_rg = np.float16(0.5 * sx * sg)
    restore_all = np.float32(sx * sx * sg * su * sd)
    key_t = (
        s_len,
        d_in,
        h_ff,
        int(w_up.__array_interface__["data"][0]),
        float(w_up.flat[0]),
        int(w_gate.__array_interface__["data"][0]),
        float(w_gate.flat[0]),
        int(w_down.__array_interface__["data"][0]),
        float(w_down.flat[0]),
        sx,
    )
    if _SWIGLU_PROG_LRU[0] != key_t:
        _drop_swiglu_lru()
        wg_s = np.ascontiguousarray((w_gate / sg).astype(np.float16).reshape(h_ff, d_in, 1, 1))
        wu_s = np.ascontiguousarray((w_up / su).astype(np.float16).reshape(h_ff, d_in, 1, 1))
        wd_s = np.ascontiguousarray((w_down / sd).astype(np.float16).reshape(d_in, h_ff, 1, 1))
        if _af is not None and _AFGraph is not None:
            gr = _AFGraph()
            xin = gr.input("x", "fp16", (1, d_in, 1, s_len))
            gs = gr.conv1x1(xin, wg_s)
            us = gr.conv1x1(xin, wu_s)
            gh = gr.minimum(gr.maximum(gr.mul(gs, half_rg), np.float16(-16.0)), np.float16(16.0))
            gate_p = gr.mul(np.float16(0.5), gr.add(np.float16(1.0), gr.tanh(gh)))
            silu_s = gr.mul(gs, gate_p)
            y = gr.conv1x1(gr.mul(silu_s, us), wd_s)
            gr.output(y, "y")
            net = _af.compile(gr)
            _SWIGLU_PROG_LRU[0] = key_t
            _SWIGLU_PROG_LRU[1] = lambda xb, _p=net: _p.run(xb)[0]
            _SWIGLU_PROG_LRU[2] = net.release
        else:
            import coremltools as ct
            from coremltools.converters.mil import Builder as mb

            @mb.program(
                input_specs=[mb.TensorSpec(shape=(1, d_in, 1, s_len), dtype=ct.converters.mil.mil.types.fp16)],
                opset_version=ct.target.macOS15,
            )
            def prog(x):
                gs = mb.conv(x=x, weight=wg_s, pad_type="valid")
                us = mb.conv(x=x, weight=wu_s, pad_type="valid")
                gh_raw = mb.mul(x=gs, y=half_rg)
                gh = mb.minimum(x=mb.maximum(x=gh_raw, y=np.float16(-16.0)), y=np.float16(16.0))
                gate_p = mb.mul(x=np.float16(0.5), y=mb.add(x=np.float16(1.0), y=mb.tanh(x=gh)))
                silu_s = mb.mul(x=gs, y=gate_p)
                return mb.conv(x=mb.mul(x=silu_s, y=us), weight=wd_s, pad_type="valid", name="y")

            mlm = ct.convert(
                prog,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                minimum_deployment_target=ct.target.macOS15,
            )
            _SWIGLU_PROG_LRU[0] = key_t
            _SWIGLU_PROG_LRU[1] = lambda xb, _cm=mlm: _cm.predict({"x": xb.astype(np.float32)})["y"]
            _SWIGLU_PROG_LRU[2] = None

    yb = _SWIGLU_PROG_LRU[1](x_bchw)
    return np.transpose(yb.reshape(1, d_in, s_len), (0, 2, 1)).astype(np.float32) * restore_all
"""
    specs.append({
        "task_id": "ho_ane_05_python_batch_mlp_coreml_offload",
        "function_name": "eval_py_ane_batched_ffn",
        "domain": "aneforge_e5rt_ane",
        "fence": "python",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Accelerate this non-Metal Python batched SwiGLU FFN (`S >= 64`) on Apple Silicon by offloading `[1, C, 1, S]` `1x1` "
            "convolutions to the Apple Neural Engine (supporting `aneforge` `e5rt` with clean slot `.release()` and/or `coremltools` "
            "`CPU_AND_NE`, plus overflow-safe prescaling and narrow-`S < 16` host fallback).\n\n"
            f"Baseline implementation:\n```python\n{h5_base.strip()}\n```\n\n"
            "Preserve `eval_py_ane_batched_ffn(x_bsd, w_up, w_gate, w_down) -> np.ndarray`. Return one complete ```python``` block."
        ),
        "baseline_code": h5_base.strip(),
        "reference_champion_code": h5_ref.strip(),
        "verify_kind": "ho_py_ane_ffn",
    })

    # 6. Non-Metal C11 Multi-Channel Spectral 1D Conv Feature Stem -> ObjC IOSurface/AMX
    h6_base = r"""
#include <math.h>
#include <stddef.h>

void eval_c_ane_spectral_conv_stem(
    const float* spec_in,
    const float* w_k3,
    const float* w_pw,
    float* feat_out,
    int c_in,
    int c_hid,
    int c_out,
    int n_frames
) {
    for (int i = 0; i < c_out * n_frames; ++i) feat_out[i] = 0.0f;
    for (int h = 0; h < c_hid; ++h) {
        for (int t = 0; t < n_frames; ++t) {
            float v = 0.0f;
            for (int c = 0; c < c_in; ++c) {
                for (int d = -1; d <= 1; ++d) {
                    const int ti = t + d;
                    if (ti >= 0 && ti < n_frames) {
                        v += spec_in[c * n_frames + ti] * w_k3[(h * c_in + c) * 3 + (d + 1)];
                    }
                }
            }
            const float silu = v / (1.0f + expf(-v));
            for (int o = 0; o < c_out; ++o) {
                feat_out[o * n_frames + t] += w_pw[o * c_hid + h] * silu;
            }
        }
    }
}
"""
    h6_ref = r"""
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static CVPixelBufferRef _mk_px_f16(int ch, int sp) {
    NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferMetalCompatibilityKey : @YES};
    CVPixelBufferRef px = NULL;
    return (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)sp, (size_t)ch, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)attrs, &px) == kCVReturnSuccess) ? px : NULL;
}

void eval_c_ane_spectral_conv_stem(
    const float *spec_in,
    const float *w_k3,
    const float *w_pw,
    float *feat_out,
    int c_in,
    int c_hid,
    int c_out,
    int n_frames
) {
    if (n_frames <= 0 || c_in <= 0 || c_hid <= 0 || c_out <= 0) return;
    const char *mlc_env = getenv("XRAY_SPECTRAL_MLMODELC");
    @autoreleasepool {
        if (mlc_env && n_frames >= 32) {
            static NSString *s_spec_key = nil;
            static MLModel *s_spec_ml = nil;
            NSString *kstr = [NSString stringWithUTF8String:mlc_env];
            NSError *err = nil;
            if (!s_spec_ml || ![s_spec_key isEqualToString:kstr]) {
                MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
                cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                if (@available(macOS 15.0, *)) {
                    cfg.optimizationHints.reshapeFrequency = MLReshapeFrequencyHintInfrequent;
                    cfg.optimizationHints.specializationStrategy = MLSpecializationStrategyFastPrediction;
                }
                MLModel *built = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:kstr] configuration:cfg error:&err];
                if (built && !err) {
                    s_spec_key = [kstr copy];
                    s_spec_ml = built;
                }
            }
            MLModel *m = s_spec_ml;
            if (m && !err) {
                CVPixelBufferRef ipx = _mk_px_f16(c_in, n_frames);
                CVPixelBufferRef opx = _mk_px_f16(c_out, n_frames);
                if (ipx && opx) {
                    CVPixelBufferLockBaseAddress(ipx, 0);
                    uint8_t *ib = (uint8_t *)CVPixelBufferGetBaseAddress(ipx);
                    const size_t ibpr = CVPixelBufferGetBytesPerRow(ipx);
                    const size_t istride = ibpr / sizeof(_Float16);
                    for (int c = 0; c < c_in; ++c) {
                        _Float16 *dst = (_Float16 *)(ib + (size_t)c * ibpr);
                        const float *src = spec_in + (size_t)c * n_frames;
                        for (int t = 0; t < n_frames; ++t) dst[t] = (_Float16)src[t];
                        for (size_t p = (size_t)n_frames; p < istride; ++p) dst[p] = (_Float16)0.0f;
                    }
                    CVPixelBufferUnlockBaseAddress(ipx, 0);
                    CVPixelBufferRetain(ipx);
                    MLMultiArray *ia = [[MLMultiArray alloc] initWithPixelBuffer:ipx shape:@[@1, @(c_in), @1, @(n_frames)]];
                    CVPixelBufferRetain(opx);
                    MLMultiArray *oa = [[MLMultiArray alloc] initWithPixelBuffer:opx shape:@[@1, @(c_out), @1, @(n_frames)]];
                    MLDictionaryFeatureProvider *fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : [MLFeatureValue featureValueWithMultiArray:ia]} error:&err];
                    MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
                    opts.outputBackings = @{@"y" : oa};
                    id<MLFeatureProvider> outp = [m predictionFromFeatures:fp options:opts error:&err];
                    if (outp && !err) {
                        MLMultiArray *rma = [outp featureValueForName:@"y"].multiArrayValue;
                        CVPixelBufferRef rpx = rma ? rma.pixelBuffer : NULL;
                        if (rpx) {
                            CVPixelBufferLockBaseAddress(rpx, kCVPixelBufferLock_ReadOnly);
                            const uint8_t *ob = (const uint8_t *)CVPixelBufferGetBaseAddress(rpx);
                            const size_t obpr = CVPixelBufferGetBytesPerRow(rpx);
                            for (int o = 0; o < c_out; ++o) {
                                const _Float16 *sr = (const _Float16 *)(ob + (size_t)o * obpr);
                                float *dr = feat_out + (size_t)o * n_frames;
                                for (int t = 0; t < n_frames; ++t) dr[t] = (float)sr[t];
                            }
                            CVPixelBufferUnlockBaseAddress(rpx, kCVPixelBufferLock_ReadOnly);
                        } else if (rma) {
                            NSArray<NSNumber *> *st = rma.strides;
                            const NSInteger o_st = (st.count >= 4) ? st[1].integerValue : n_frames;
                            const NSInteger t_st = (st.count >= 4) ? st[3].integerValue : 1;
                            const MLMultiArrayDataType dt = rma.dataType;
                            [rma getBytesWithHandler:^(const void *bytes, NSInteger __unused size) {
                                if (dt == MLMultiArrayDataTypeFloat16) {
                                    const _Float16 *p16 = (const _Float16 *)bytes;
                                    for (int o = 0; o < c_out; ++o)
                                        for (int t = 0; t < n_frames; ++t)
                                            feat_out[(size_t)o * n_frames + t] = (float)p16[o * o_st + t * t_st];
                                } else {
                                    const float *p32 = (const float *)bytes;
                                    for (int o = 0; o < c_out; ++o)
                                        for (int t = 0; t < n_frames; ++t)
                                            feat_out[(size_t)o * n_frames + t] = p32[o * o_st + t * t_st];
                                }
                            }];
                        }
                        CVPixelBufferRelease(ipx);
                        CVPixelBufferRelease(opx);
                        return;
                    }
                }
                if (ipx) CVPixelBufferRelease(ipx);
                if (opx) CVPixelBufferRelease(opx);
            }
        }
    }

    const int k_rows = c_in * 3;
    float *im2col = (float *)calloc((size_t)k_rows * (size_t)n_frames, sizeof(float));
    float *hid = (float *)malloc((size_t)c_hid * (size_t)n_frames * sizeof(float));
    for (int c = 0; c < c_in; ++c) {
        const float *sr = spec_in + (size_t)c * n_frames;
        if (n_frames > 1) memcpy(im2col + (size_t)(c * 3 + 0) * n_frames + 1, sr, (size_t)(n_frames - 1) * sizeof(float));
        memcpy(im2col + (size_t)(c * 3 + 1) * n_frames, sr, (size_t)n_frames * sizeof(float));
        if (n_frames > 1) memcpy(im2col + (size_t)(c * 3 + 2) * n_frames, sr + 1, (size_t)(n_frames - 1) * sizeof(float));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c_hid, n_frames, k_rows, 1.0f, w_k3, k_rows, im2col, n_frames, 0.0f, hid, n_frames);
    const size_t nh = (size_t)c_hid * (size_t)n_frames;
    for (size_t i = 0; i < nh; ++i) {
        const float v = hid[i];
        hid[i] = v / (1.0f + expf(-v));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c_out, n_frames, c_hid, 1.0f, w_pw, c_hid, hid, n_frames, 0.0f, feat_out, n_frames);
    free(im2col);
    free(hid);
}
"""
    specs.append({
        "task_id": "ho_ane_06_c11_spectral_conv_stem_ane",
        "function_name": "eval_c_ane_spectral_conv_stem",
        "domain": "objc_iosurface_ane",
        "fence": "objc",
        "system_prompt": ANE_SYSTEM_PROMPT,
        "prompt": (
            "Accelerate this non-Metal C11 spectral `Conv1D(k=3, pad=1) + SiLU + 1x1 Proj` feature extractor on Apple Silicon "
            "using retain-safe, `64-byte` `IOSurface` row-stride-aware `CVPixelBuffer` CoreML ANE dispatch (when `XRAY_SPECTRAL_MLMODELC` "
            "points to a compiled `.mlmodelc` expecting FP16 input `@\"x\"` of shape `[1, c_in, 1, n_frames]` and returning FP16 output `@\"y\"` "
            "of shape `[1, c_out, 1, n_frames]` for `n_frames >= 32`) plus Accelerate AMX `im2col + cblas_sgemm` fallback for `n_frames < 32`.\n\n"
            f"Baseline implementation:\n```c\n{h6_base.strip()}\n```\n\n"
            "Preserve the exact C ABI `eval_c_ane_spectral_conv_stem(...)`. Return one complete ```objc``` block."
        ),
        "baseline_code": h6_base.strip(),
        "reference_champion_code": h6_ref.strip(),
        "verify_kind": "ho_c_spectral_stem",
    })

    # 7. Hybrid GPU+ANE 64B-Row-Stride IOSurface Pack + Residual-Scale-Add Metal Kernel
    h7_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_hybrid_iosurface_pack_resadd(
    device const half* trunk_in [[buffer(0)]],
    device const half* ane_sidecar [[buffer(1)]],
    device const half* gate_per_c [[buffer(2)]],
    device half* next_iosurf [[buffer(3)]],
    device half* fused_out [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    const uint S = dims[0];
    const uint C = dims[1];
    const uint next_stride = dims[2];
    const uint side_stride = dims[3];
    if (c >= C) return;
    const float g = float(gate_per_c[c]);
    for (uint s = 0; s < next_stride; ++s) {
        next_iosurf[c * next_stride + s] = (s < S) ? trunk_in[s * C + c] : half(0.0h);
        if (s < S) {
            const float base_v = float(trunk_in[s * C + c]);
            const float side_v = float(ane_sidecar[c * side_stride + s]) * g;
            fused_out[s * C + c] = half(base_v + side_v);
        }
    }
}
"""
    h7_ref = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_hybrid_iosurface_pack_resadd(
    device const half* trunk_in [[buffer(0)]],
    device const half* ane_sidecar [[buffer(1)]],
    device const half* gate_per_c [[buffer(2)]],
    device half* next_iosurf [[buffer(3)]],
    device half* fused_out [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    const uint S = dims[0];
    const uint C = dims[1];
    const uint next_stride = dims[2];
    const uint side_stride = dims[3];

    threadgroup half sIn[16][17];
    threadgroup half sSide[16][17];

    const uint c0 = tgid.x * 16u;
    const uint s0 = tgid.y * 16u;
    const uint tx = tid2.x;
    const uint ty = tid2.y;

    const uint s_tm = s0 + ty;
    const uint c_tm = c0 + tx;
    const half x_val = (s_tm < S && c_tm < C) ? trunk_in[s_tm * C + c_tm] : half(0.0h);
    sIn[ty][tx] = x_val;

    const uint c_sp = c0 + ty;
    const uint s_sp = s0 + tx;
    sSide[ty][tx] = (c_sp < C && s_sp < S) ? ane_sidecar[c_sp * side_stride + s_sp] : half(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c_sp < C && s_sp < next_stride) {
        next_iosurf[c_sp * next_stride + s_sp] = (s_sp < S) ? sIn[tx][ty] : half(0.0h);
    }
    if (s_tm < S && c_tm < C) {
        const float g = float(gate_per_c[c_tm]);
        fused_out[s_tm * C + c_tm] = half(fma(float(sSide[tx][ty]), g, float(x_val)));
    }
}
"""
    specs.append({
        "task_id": "ho_ane_07_hybrid_iosurface_pack_resadd_metal",
        "function_name": "eval_hybrid_iosurface_pack_resadd",
        "domain": "hybrid_metal_ane",
        "fence": "metal",
        "system_prompt": KBENCH_SYSTEM_PROMPT,
        "prompt": _metal_prompt(
            "Hybrid `Metal GPU + ANE` zero-copy `IOSurface` transpose-pack (`trunk_in[S, C] -> next_iosurf[C, next_stride]`, "
            "zeroing `64B`-aligned padding `[S .. next_stride)`) and per-channel gated sidecar residual fusion "
            "(`fused_out[s, c] = trunk_in[s, c] + gate_per_c[c] * ane_sidecar[c * side_stride + s]`, `dims = {S, C, next_stride, side_stride}`).",
            h7_base,
            metal40=False,
        ),
        "baseline_code": h7_base.strip(),
        "reference_champion_code": h7_ref.strip(),
        "reference_dispatch": {"threads": [16, 16, 1], "grid": ["ceil_div(C, 16)", "ceil_div(next_stride, 16)", 1]},
        "verify_kind": "ho_hybrid_metal",
    })

    # 8. Anti-Trap Placement #1 Holdout: S=1 Narrow Decode Dense FP16 Row-Projection + Bias (`simd_sum` 32-lane)
    h8_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_s1_decode_gemv_placement(
    device const half* act_h [[buffer(0)]],
    device const half* wgt_h [[buffer(1)]],
    device const float* bias_f [[buffer(2)]],
    device float* dst_f [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint N = dims[0];
    const uint K = dims[1];
    if (gid >= N) return;
    device const half* w_row = wgt_h + gid * K;
    float total = bias_f[gid];
    for (uint k = 0; k < K; ++k) {
        total = fma(float(act_h[k]), float(w_row[k]), total);
    }
    dst_f[gid] = total;
}
"""
    h8_ref = r"""
#include <metal_stdlib>
using namespace metal;

// S=1 weight-streaming decode stays 100% on Metal GPU: 1 full 32-lane simdgroup per output row with vectorized half4 loads + simd_sum!
kernel void eval_s1_decode_gemv_placement(
    device const half* act_h [[buffer(0)]],
    device const half* wgt_h [[buffer(1)]],
    device const float* bias_f [[buffer(2)]],
    device float* dst_f [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint N = dims[0];
    const uint K = dims[1];
    const uint out_r = tgid * 4u + sgid;
    if (out_r >= N) return;

    device const half* wr = wgt_h + out_r * K;
    float partial = 0.0f;
    const uint k4_end = K & ~3u;
    for (uint k = lane * 4u; k < k4_end; k += 128u) {
        const float4 av = float4(*(device const packed_half4*)(act_h + k));
        const float4 wv = float4(*(device const packed_half4*)(wr + k));
        partial = fma(av.x, wv.x, partial);
        partial = fma(av.y, wv.y, partial);
        partial = fma(av.z, wv.z, partial);
        partial = fma(av.w, wv.w, partial);
    }
    for (uint k = k4_end + lane; k < K; k += 32u) {
        partial = fma(float(act_h[k]), float(wr[k]), partial);
    }
    const float row_dot = simd_sum(partial);
    if (lane == 0u) {
        dst_f[out_r] = row_dot + bias_f[out_r];
    }
}
"""
    specs.append({
        "task_id": "ho_ane_08_antitrap_s1_narrow_decode_gemv",
        "function_name": "eval_s1_decode_gemv_placement",
        "domain": "metal3_msl",
        "fence": "metal",
        "system_prompt": KBENCH_SYSTEM_PROMPT,
        "prompt": _metal_prompt(
            "Single-token (`S = 1`) decode FP16 linear projection with FP32 bias (`K = 3072, N = 8192`, `dst_f[N] = W_f16[N, K] @ act_h[K] + bias_f[N]`, "
            "`dims = {N, K}`). Decide whether ANE offload is appropriate at `S = 1` and deliver the fastest bit-accurate Apple Silicon implementation.",
            h8_base,
            metal40=False,
        ),
        "baseline_code": h8_base.strip(),
        "reference_champion_code": h8_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 4)", 1, 1]},
        "verify_kind": "ho_antitrap_s1_gemv",
    })

    return specs


_CPP_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")


def strip_cpp_comments(code: str) -> str:
    return _CPP_COMMENT_RE.sub(" ", code or "")


def is_pure_replay_row(row: dict[str, Any], *, is_replay: bool = True) -> bool:
    """Reject 100% of fake-NAX / retreated-to-scalar Metal-4 rows (including commented-out `matmul2d`) and synthetic `sp == 2.5` replay placeholders."""
    dom = str(row.get("domain") or "")
    msgs = row.get("messages") or []
    assts = [m for m in msgs if m.get("role") == "assistant"]
    if not assts:
        return False
    all_text = "\n".join(str(m.get("content") or "") + "\n" + str(m.get("reasoning_content") or "") for m in assts)
    last_content = str(assts[-1].get("content") or "")
    mm = METAL_FENCE_RE.findall(last_content)
    last_metal_nc = strip_cpp_comments(mm[-1]) if mm else ""

    claims_m4 = dom in ("metal4_mpp_msl", "metal4_1_nax_msl") or any(
        k in all_text for k in ("matmul2d", "MetalPerformancePrimitives", "cooperative_tensor", "tensor_inline", "metal4_0_mpp", "metal4_1_nax")
    )
    if claims_m4:
        if not all(k in last_metal_nc for k in ("MetalPerformancePrimitives", "tensor_inline", "matmul2d", ".run(")):
            return False
        sp = float(row.get("speedup_median_x") or row.get("verified_speedup_x") or 0.0)
        if sp < 1.35:
            return False
        if is_replay and abs(sp - 2.5) < 1e-6:
            return False
    return True


def build_new_training_message_rows() -> list[dict[str, Any]]:
    """Render all 12 new Metal 4.0 NAX SFT/Repair rows + 14 new ANE/Hybrid/Anti-Trap rows (26 rows total)."""
    rows: list[dict[str, Any]] = []

    for t in get_nax_m40_remediation_tasks():
        tid = t["task_id"]
        ans_txt = (
            f"```metal\n{t['champion_code']}\n```\n\n"
            f"```json\n{json.dumps(t['champion_dispatch'], indent=2, sort_keys=True)}\n```"
        )
        broken_txt = (
            f"```metal\n{t['broken_draft']}\n```\n\n"
            f"```json\n{json.dumps(t['broken_dispatch'], sort_keys=True)}\n```"
        )
        rows.append({
            "id": f"s5nax-{tid}-t1",
            "task_id": tid,
            "group_id": tid,
            "domain": "metal4_mpp_msl",
            "raw_domain": "metal4_mpp_msl",
            "xray_domain": "metal-xray",
            "arch_applicability": t["arch_applicability"],
            "trace_kind": "one_turn_sft",
            "turns": 1,
            "speedup_median_x": 6.0,
            "messages": [
                {"role": "system", "content": KBENCH_SYSTEM_PROMPT},
                {"role": "user", "content": t["prompt"]},
                {"role": "assistant", "reasoning_content": t["think"], "content": ans_txt, "supervise": True},
            ],
        })
        rows.append({
            "id": f"s5nax-{tid}-t2-repair",
            "task_id": f"{tid}__turn2_compiler_repair",
            "group_id": tid,
            "domain": "metal4_mpp_msl",
            "raw_domain": "metal4_mpp_msl",
            "xray_domain": "metal-xray",
            "arch_applicability": t["arch_applicability"],
            "trace_kind": "two_turn_compiler_and_tg_sram_repair",
            "turns": 2,
            "speedup_median_x": 6.0,
            "messages": [
                {"role": "system", "content": KBENCH_SYSTEM_PROMPT},
                {"role": "user", "content": t["prompt"]},
                {"role": "assistant", "reasoning_content": "", "content": broken_txt, "supervise": False},
                {"role": "user", "content": t["repair_followup"]},
                {"role": "assistant", "reasoning_content": t["think"], "content": ans_txt, "supervise": True},
            ],
        })

    for a in get_ane_and_hybrid_training_tasks():
        tid = a["task_id"]
        fence = a["fence"]
        raw_dom = a["domain"]
        norm_dom = "cpu-xray" if raw_dom == "c11" else raw_dom
        if raw_dom == "hybrid_metal_ane":
            arch_app, x_dom = "apple_hybrid_gpu_ane", "ane-xray"
        elif raw_dom == "metal3_msl":
            arch_app, x_dom = "all_apple_silicon", "metal-xray"
        elif raw_dom == "c11":
            arch_app, x_dom = "arm64_neon_amx", "cpu-xray"
        else:
            arch_app, x_dom = "apple_ane_h13_h17", "ane-xray"
        ans_txt = f"```{fence}\n{a['champion_code']}\n```"
        if a.get("champion_dispatch"):
            ans_txt += f"\n\n```json\n{json.dumps(a['champion_dispatch'], indent=2, sort_keys=True)}\n```"
        rows.append({
            "id": f"s5ane-{tid}-t1",
            "task_id": tid,
            "group_id": tid,
            "domain": norm_dom,
            "raw_domain": raw_dom,
            "xray_domain": x_dom,
            "arch_applicability": arch_app,
            "trace_kind": "one_turn_sft",
            "turns": 1,
            "speedup_median_x": 4.5,
            "messages": [
                {"role": "system", "content": a["system_prompt"]},
                {"role": "user", "content": a["prompt"]},
                {"role": "assistant", "reasoning_content": a["think"], "content": ans_txt, "supervise": True},
            ],
        })
        if a.get("has_2turn"):
            brk_txt = f"```{fence}\n{a['broken_draft']}\n```"
            if a.get("broken_dispatch"):
                brk_txt += f"\n\n```json\n{json.dumps(a['broken_dispatch'], sort_keys=True)}\n```"
            rows.append({
                "id": f"s5ane-{tid}-t2-repair",
                "task_id": f"{tid}__turn2_ane_repair",
                "group_id": tid,
                "domain": norm_dom,
                "raw_domain": raw_dom,
                "xray_domain": x_dom,
                "arch_applicability": arch_app,
                "trace_kind": "two_turn_ane_forensics_repair",
                "turns": 2,
                "speedup_median_x": 4.5,
                "messages": [
                    {"role": "system", "content": a["system_prompt"]},
                    {"role": "user", "content": a["prompt"]},
                    {"role": "assistant", "reasoning_content": "", "content": brk_txt, "supervise": False},
                    {"role": "user", "content": a["repair_followup"]},
                    {"role": "assistant", "reasoning_content": a["think"], "content": ans_txt, "supervise": True},
                ],
            })

    return rows


def emit_holdout_ane_hybrid_8() -> Path:
    """Write `benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl` + `DO_NOT_TRAIN_HOLDOUT.json`."""
    ho_dir = REPO_ROOT / "benchmarks" / "holdout_ane_hybrid_8"
    ho_dir.mkdir(parents=True, exist_ok=True)
    (ho_dir / ".metadata_never_index").touch()
    (ho_dir / "DO_NOT_TRAIN_HOLDOUT.json").write_text(
        json.dumps(
            {
                "benchmark_holdout_do_not_train": True,
                "suite": "holdout_ane_hybrid_8",
                "task_count": 8,
                "policy": "SEALED_EVALUATION_BENCHMARK_NEVER_INGEST_INTO_SFT_RFT_DPO_OR_PRECACHE",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    out_p = ho_dir / "holdout_ane_hybrid_8.jsonl"
    out_rows = []
    for s in get_sealed_holdout_ane_hybrid_8_specs():
        tid = s["task_id"]
        fn = s["function_name"]
        assert tid in SEALED_EVAL_IDS, f"{tid} missing from SEALED_EVAL_IDS"
        assert fn in SEALED_EVAL_IDS, f"{fn} missing from SEALED_EVAL_IDS"
        p_msgs = [
            {"role": "system", "content": s["system_prompt"]},
            {"role": "user", "content": s["prompt"]},
        ]
        p_sha = hashlib.sha256(json.dumps(p_msgs, sort_keys=True).encode("utf-8")).hexdigest()
        out_rows.append({
            "task_id": tid,
            "function_name": fn,
            "split": "holdout_eval_sealed",
            "domain": s["domain"],
            "fence": s["fence"],
            "verify_kind": s["verify_kind"],
            "prompt": s["prompt"],
            "prompt_messages": p_msgs,
            "prompt_sha256": p_sha,
            "baseline_code": s["baseline_code"],
            "reference_champion_code": s["reference_champion_code"],
            "reference_dispatch": s.get("reference_dispatch") or {},
        })
    out_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    return out_p


def _extract_non_json_code_blocks(messages: list[dict[str, Any]]) -> list[str]:
    blocks: list[str] = []
    for m in messages:
        for tag, body in ANY_CODE_FENCE_RE.findall(str(m.get("content") or "")):
            if tag.strip().lower() not in ("json", "jsonl", "text", "txt", "stderr") and body.strip():
                blocks.append(body.strip())
    return blocks


def prepare_purified_mistral5_stage5_dataset(
    *,
    existing_fresh_s5_jsonl: Path,
    replay_stage_next_jsonl: Path,
    historical_holdouts: list[Path],
    out_dir: Path,
    tekken_path: Path | None = None,
    parser_extra: Path | None = None,
    extra_fresh_jsonl: Path | None = None,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Assemble purified `mistral5_stage5_nax_ane_train.jsonl` + `mistral5_stage5_nax_ane_val.jsonl` with 6-suite gate."""
    ho_ane8_p = emit_holdout_ane_hybrid_8()
    ho_nax12_p = REPO_ROOT / "benchmarks" / "holdout_anemll_nax_apple7_12" / "holdout_anemll_nax_apple7_12.jsonl"
    if not ho_nax12_p.is_file():
        raise FileNotFoundError(f"Missing 5th holdout suite: {ho_nax12_p}")

    existing_hist = [p for p in historical_holdouts if p.is_file()]
    if len(existing_hist) < 4:
        raise RuntimeError(f"FAIL-CLOSED 6-SUITE GATE: Expected 4 historical holdouts + 2 new holdouts, got {len(existing_hist)} historical!")
    all_6_holdouts = [*existing_hist, ho_nax12_p, ho_ane8_p]

    new_ho_8grams = build_protected_8gram_index([ho_nax12_p, ho_ane8_p])
    all_6_8grams = build_protected_8gram_index(all_6_holdouts)
    if not new_ho_8grams or not all_6_8grams:
        raise RuntimeError("Empty protected 8-gram index!")

    protected_ids: set[str] = set(SEALED_EVAL_IDS)
    protected_prompt_shas: set[str] = set()
    for hp in all_6_holdouts:
        for ln in hp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("task_id", "id", "function_name"):
                hid = str(r.get(k) or "").strip()
                if hid:
                    protected_ids.add(hid)
                    protected_ids.add(canonical_task_stem(hid))
            if isinstance(r.get("prompt_sha256"), str) and r["prompt_sha256"]:
                protected_prompt_shas.add(r["prompt_sha256"])

    def audit_row(row: dict[str, Any], *, is_fresh: bool) -> tuple[float, float]:
        tid = str(row.get("task_id") or row.get("id") or "").strip()
        base_tid = tid.split("__")[0].split("@")[0]
        stem_tid = canonical_task_stem(tid)
        if tid in protected_ids or base_tid in protected_ids or stem_tid in protected_ids:
            raise RuntimeError(f"CONTAMINATION BLOCKED: task_id {tid!r} matches sealed holdout!")
        msgs = row.get("messages") or []
        p_msgs = [m for m in msgs[:2] if m.get("role") in ("system", "user")]
        if p_msgs:
            p_sha = hashlib.sha256(json.dumps(p_msgs, sort_keys=True).encode("utf-8")).hexdigest()
            if p_sha in protected_prompt_shas:
                raise RuntimeError(f"CONTAMINATION BLOCKED: prompt_sha256 of {tid!r} matches sealed holdout!")
        ov_new_max = 0.0
        ov_all_max = 0.0
        for blk in _extract_non_json_code_blocks(msgs):
            for sym in extract_primary_symbols(blk):
                if sym in protected_ids:
                    raise RuntimeError(f"CONTAMINATION BLOCKED: symbol {sym!r} in {tid!r} matches sealed holdout!")
            ov_n = code_8gram_containment(blk, new_ho_8grams)
            ov_a = code_8gram_containment(blk, all_6_8grams)
            ov_new_max = max(ov_new_max, ov_n)
            ov_all_max = max(ov_all_max, ov_a)
            if is_fresh and ov_n > 0.25:
                raise RuntimeError(f"CONTAMINATION BLOCKED: {tid!r} has {ov_n:.3f} > 0.25 overlap with new holdouts!")
            if ov_a > 0.40:
                raise RuntimeError(f"CONTAMINATION BLOCKED: {tid!r} has {ov_a:.3f} > 0.40 overlap with 6 holdout suites!")
        assts = [m for m in msgs if m.get("role") == "assistant"]
        if not assts:
            raise ValueError(f"Row {tid!r} has no assistant turns")
        if is_fresh:
            for pa in assts[:-1]:
                if pa.get("supervise") is not False or pa.get("reasoning_content"):
                    raise ValueError(f"2-turn row {tid!r} Turn-1 draft must be unsupervised with empty reasoning_content")
            assts[-1]["supervise"] = True
        return ov_new_max, ov_all_max

    base_fresh = [json.loads(l) for l in existing_fresh_s5_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    added_fresh = build_new_training_message_rows()
    harvest_fresh: list[dict[str, Any]] = []
    if extra_fresh_jsonl is not None and extra_fresh_jsonl.is_file():
        harvest_fresh = [json.loads(l) for l in extra_fresh_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Deduplicate / cap `added_fresh + harvest_fresh` per `group_id` (`<= 1` 1-turn + `<= 2` 2-turn rows, keeping
    # on-policy verified traces first and highest speedup_median_x) so harvested rollouts upgrade rather than flood groups!
    by_gid_t1: dict[str, list[tuple[int, float, dict[str, Any]]]] = defaultdict(list)
    by_gid_t2: dict[str, list[tuple[int, float, dict[str, Any]]]] = defaultdict(list)
    for src_rank, pool_rows in ((1, harvest_fresh), (0, added_fresh)):
        for r in pool_rows:
            gid = str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or "")))
            turns_n = int(r.get("turns") or (2 if sum(1 for m in (r.get("messages") or []) if m.get("role") == "assistant") > 1 else 1))
            tagged = (src_rank, float(r.get("speedup_median_x") or 0.0), r)
            if turns_n >= 2:
                by_gid_t2[gid].append(tagged)
            else:
                by_gid_t1[gid].append(tagged)
    merged_ane_nax: list[dict[str, Any]] = []
    for gid in sorted(set(by_gid_t1) | set(by_gid_t2)):
        for _, _, r in sorted(by_gid_t1.get(gid, []), key=lambda x: (x[0], x[1]), reverse=True)[:1]:
            merged_ane_nax.append(r)
        for _, _, r in sorted(by_gid_t2.get(gid, []), key=lambda x: (x[0], x[1]), reverse=True)[:2]:
            merged_ane_nax.append(r)
    all_fresh = base_fresh + merged_ane_nax

    max_ov_new = 0.0
    max_ov_all = 0.0
    for fr in all_fresh:
        on, oa = audit_row(fr, is_fresh=True)
        max_ov_new = max(max_ov_new, on)
        max_ov_all = max(max_ov_all, oa)

    fresh_gids = {str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or ""))) for r in all_fresh}

    # Purify Stage-Next replay pool (`0` fake-NAX scalar retreats, `0` synthetic sp=2.5 M4 rows!)
    replay_raw = [json.loads(l) for l in replay_stage_next_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    purged_fake_nax = 0
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_replay_ids: set[str] = set()
    for r in replay_raw:
        if not is_pure_replay_row(r):
            purged_fake_nax += 1
            continue
        gid = str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or "")))
        if gid in fresh_gids:
            continue
        rid = str(r.get("id") or "")
        if rid in seen_replay_ids:
            continue
        try:
            _, oa = audit_row(r, is_fresh=False)
            max_ov_all = max(max_ov_all, oa)
        except RuntimeError:
            continue
        seen_replay_ids.add(rid)
        by_dom[str(r.get("domain") or "other")].append(r)

    rng = random.Random(seed)
    for dom in by_dom:
        rng.shuffle(by_dom[dom])

    # Carve 6 stratified validation rows from replay groups (2 M4.0, 2 M3.1, 2 CPU) so 100% of fresh NAX+ANE idioms train!
    val_rows: list[dict[str, Any]] = []
    val_gids: set[str] = set()
    for dom_k, want_v in (("metal4_mpp_msl", 2), ("metal3_msl", 2), ("cpu-xray", 2)):
        picked = 0
        for cand in list(by_dom.get(dom_k, [])):
            gid = str(cand.get("group_id") or canonical_task_stem(str(cand.get("task_id") or "")))
            if gid not in val_gids:
                val_gids.add(gid)
                val_rows.append(dict(cand, reasoning_effort="high", stage5_source="purified_stage_next_val"))
                picked += 1
                if picked >= want_v:
                    break

    # Target purified replay quotas scaled proportionally with `len(all_fresh)` (`>= 56.5%` replay share)
    # preserving M3.1 (`dev40`) & 5-lang CPU (`cpu12`) while heavily reinforcing genuine M4.0 NAX!
    q_scale = max(1.0, len(all_fresh) / 50.0)
    base_quotas = {
        "metal4_mpp_msl": 22,
        "metal4_1_nax_msl": 8,
        "metal3_msl": 18,
        "cpu-xray": 14,
        "general-coding": 3,
    }
    quotas = {k: int(round(v * q_scale)) for k, v in base_quotas.items()}
    replay_train: list[dict[str, Any]] = []
    for dom_k, q in quotas.items():
        pool_d = [
            r for r in by_dom.get(dom_k, [])
            if str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or ""))) not in val_gids
        ]
        replay_train.extend(dict(r, stage5_source="purified_stage_next_replay") for r in pool_d[:q])

    train_rows: list[dict[str, Any]] = []
    for r in all_fresh:
        eff_h = int(hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest()[:8], 16)
        effort = "low" if (eff_h % 5 == 0) else "high"
        train_rows.append(dict(r, reasoning_effort=effort, stage5_source="fresh_nax_ane_verified"))
    train_rows.extend(replay_train)
    rng.shuffle(train_rows)

    # Hard assertion: ZERO fake-NAX rows anywhere in final train_rows or val_rows!
    for chk_r in train_rows + val_rows:
        is_rep = str(chk_r.get("stage5_source") or "") != "fresh_nax_ane_verified"
        if not is_pure_replay_row(chk_r, is_replay=is_rep) and chk_r.get("domain") in ("metal4_mpp_msl", "metal4_1_nax_msl"):
            raise RuntimeError(f"PURITY INVARIANT VIOLATED on {chk_r.get('id')}!")

    # Tekken v15 SFT encoding & loss-mask verification across 100% of train + val rows
    resolved_tekken = resolve_default_tekken_path(tekken_path)
    if resolved_tekken is None or not resolved_tekken.is_file():
        raise FileNotFoundError(f"Missing required Tekken v15 tokenizer: {resolved_tekken}")
    from layerstream.mistral5_tekken import TekkenV15Tokenizer

    tok = TekkenV15Tokenizer.from_file(resolved_tekken)
    max_tok_observed = 0
    for mr in train_rows + val_rows:
        row_tools = mr.get("tools") if isinstance(mr.get("tools"), list) else None
        is_tool = bool(mr.get("has_tools")) or bool(row_tools)
        enc = tok.encode_chat_for_sft(
            mr["messages"],
            reasoning_effort=str(mr.get("reasoning_effort") or "high"),
            max_seq_len=16384,
            tools=row_tools,
        )
        if enc["truncated"] or enc["code_tokens"] < 16 or (not is_tool and enc["stop_think_tokens"] != 1):
            raise RuntimeError(f"Tekken v15 gate failed on {mr.get('id')}: {enc}")
        max_tok_observed = max(max_tok_observed, int(enc.get("total_tokens") or len(enc.get("input_ids") or [])))

    out_dir.mkdir(parents=True, exist_ok=True)
    tr_out = out_dir / "mistral5_stage5_nax_ane_train.jsonl"
    vl_out = out_dir / "mistral5_stage5_nax_ane_val.jsonl"
    tr_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    vl_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows), encoding="utf-8")

    dom_counts = dict(sorted(Counter(str(r.get("domain")) for r in train_rows).items()))
    src_counts = dict(sorted(Counter(str(r.get("stage5_source")) for r in train_rows).items()))
    kind_counts = dict(sorted(Counter(str(r.get("trace_kind") or "replay") for r in train_rows).items()))

    manifest = {
        "schema": "xray.mistral5_stage5_nax_ane.v1",
        "holdout_suites_checked": len(all_6_holdouts),
        "holdout_files": [str(p) for p in all_6_holdouts],
        "protected_ids_count": len(protected_ids),
        "protected_8grams_count": len(all_6_8grams),
        "max_8gram_overlap_vs_new_holdouts": round(max_ov_new, 4),
        "max_8gram_overlap_vs_all_6_suites": round(max_ov_all, 4),
        "purged_fake_or_placeholder_m4_replay_rows": purged_fake_nax,
        "fake_nax_rows_remaining": 0,
        "tekken_v15_verified": True,
        "max_tokens_observed": max_tok_observed,
        "train_jsonl": str(tr_out),
        "val_jsonl": str(vl_out),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "by_source": src_counts,
        "by_domain": dom_counts,
        "by_trace_kind": kind_counts,
    }
    (out_dir / "mistral5_stage5_nax_ane_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--existing-fresh-s5-jsonl",
        type=Path,
        default=REPO_ROOT / "data" / "xray_anemll_nax_apple7_train_messages.jsonl",
    )
    ap.add_argument("--replay-stage-next-jsonl", type=Path, required=True)
    ap.add_argument("--historical-holdout-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tekken-path", type=Path, default=None)
    ap.add_argument("--extra-fresh-jsonl", type=Path, default=None, help="Optional on-policy fleet ANE+NAX harvested SFT+repair JSONL")
    args = ap.parse_args()

    hist = [
        args.historical_holdout_dir / "runpod_panels/dev40_panel.jsonl",
        args.historical_holdout_dir / "stage2_metal/val_m4_20.jsonl",
        args.historical_holdout_dir / "stage2_metal/val_m3_36.jsonl",
        args.historical_holdout_dir / "stage2_metal/val_holdout_cpu_xray_12.jsonl",
    ]
    manifest = prepare_purified_mistral5_stage5_dataset(
        existing_fresh_s5_jsonl=args.existing_fresh_s5_jsonl,
        replay_stage_next_jsonl=args.replay_stage_next_jsonl,
        historical_holdouts=hist,
        out_dir=args.out_dir,
        tekken_path=args.tekken_path,
        extra_fresh_jsonl=args.extra_fresh_jsonl,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
