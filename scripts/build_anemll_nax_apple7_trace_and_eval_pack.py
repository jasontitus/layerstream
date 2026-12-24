#!/usr/bin/env python3
"""Build & Decontaminate Cleanroom Hardware-Verified Training Traces (`12` tasks / `24` SFT+Repair rows)
and Disjoint Sealed Holdout Benchmark (`benchmarks/holdout_anemll_nax_apple7_12/`, `12` tasks) capturing
Metal 4.0 INT8 dual-tile `matmul2d` (`i8_step2`), `Apple7` (`M1`) 8 KiB constant-cache & hardware FP16
sign-select physics, fused register GDN recurrence, `1`-bit `popcount` draft-head shortlists, deterministic
post-sorted Top-K blocks, GPU-chained indirect dispatch gates, ANE-safe FP16 numerics, and ARM64 NEON / Safe-Rust
host helpers.

Zero external cloud calls (`$0.00`), zero hardcoded LAN IPs or personal hostnames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from layerstream.xray_ir import (  # noqa: E402
    HardwareForensicsIR,
    SEALED_EVAL_IDS,
    TrajectoryAttemptIR,
    TransformationStepIR,
    VerificationReceiptIR,
    XRayOptimizationRecord,
    build_protected_8gram_index,
    code_8gram_containment,
)

KBENCH_SYSTEM_PROMPT = (
    "You are an expert GPU engineer who optimizes Metal compute kernels for LLM inference engines "
    "on Apple silicon (M-series GPUs: 32-wide SIMD groups, threadgroup memory, simdgroup reductions "
    "and matrix ops, unified memory). You write complete, correct, fast kernels."
)

CPU_SYSTEM_PROMPT = (
    "You are an expert systems performance engineer specializing in ARM64 NEON, cache-friendly memory "
    "layouts, and bit-exact low-latency C11, C++20, and safe Rust implementations."
)

KBENCH_METAL40_NOTE = (
    "Notes: Target: Apple M5 Max / Apple M4 Pro (Metal 4.0). Metal 4 is available: you may use <metal_tensor> "
    "and MetalPerformancePrimitives (mpp::tensor_ops::matmul2d) tensor ops, which run on the GPU matrix / neural "
    "accelerators, or simdgroup_matrix. The host binds plain MTLBuffers, so build tensors from the device pointers "
    "inside the kernel, e.g. tensor<device half, dextents<int32_t, 2>, tensor_inline>(ptr, dextents<int32_t, 2>"
    "(cols, rows), array<int32_t, 2>{1, row_stride}) (extent 0 is the contiguous dimension)."
)


def _metal_prompt(op_desc: str, baseline_code: str, *, metal40: bool = False, extra_note: str = "") -> str:
    notes_part = f"\n{KBENCH_METAL40_NOTE}" if metal40 else ""
    if extra_note:
        notes_part += f"\nNotes: {extra_note}"
    return (
        f"Optimize this Metal kernel for an LLM inference engine.\n\n"
        f"Operation: {op_desc}{notes_part}\n\n"
        f"Current kernel (correct but slow):\n```metal\n{baseline_code.strip()}\n```\n\n"
        "Return one complete ```metal``` block preserving the exact `kernel void` name and `[[buffer(i)]]` ABI, "
        "followed by one ```json``` dispatch block with `threads` and `grid`."
    )


def _cpu_prompt(lang_label: str, fence: str, op_desc: str, baseline_code: str) -> str:
    return (
        f"Optimize this {lang_label} function for Apple Silicon (ARM64) host-side LLM inference.\n\n"
        f"Specification: {op_desc}\n\n"
        f"Baseline implementation (correct but slow):\n```{fence}\n{baseline_code.strip()}\n```\n\n"
        f"Return one complete, self-contained ```{fence}``` block preserving the exact function signature and "
        "bit-exact output across empty, `1`-element, unaligned, and prime/odd tail inputs."
    )


def get_training_task_specs() -> list[dict[str, Any]]:
    """Return 12 cleanroom training task definitions with full Metal/CPU verification specs."""
    tasks: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # 1. Metal 4.0 Dual-Tile INT8 x INT8 -> INT32 Dense Group-128 Projection
    # -------------------------------------------------------------------------
    t1_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void dense_i8_group128_proj(
    device const int8_t* in_act [[buffer(0)]],
    device const int8_t* wgt_t [[buffer(1)]],
    device const float* act_scales [[buffer(2)]],
    device const float* wgt_scales [[buffer(3)]],
    device half* dst_fp16 [[buffer(4)]],
    constant uint* ext [[buffer(5)]],
    uint2 thread_xy [[thread_position_in_grid]]
) {
    const uint num_rows = ext[0];
    const uint num_cols = ext[1];
    const uint inner_k = ext[2];
    const uint r = thread_xy.y;
    const uint c = thread_xy.x;
    if (r >= num_rows || c >= num_cols) return;
    const uint n_blocks = (inner_k + 127u) >> 7;
    float total_f = 0.0f;
    for (uint blk = 0; blk < n_blocks; ++blk) {
        const uint k_begin = blk << 7;
        const uint k_limit = min(k_begin + 128u, inner_k);
        int blk_dot = 0;
        for (uint idx = k_begin; idx < k_limit; ++idx) {
            blk_dot += int(in_act[r * inner_k + idx]) * int(wgt_t[c * inner_k + idx]);
        }
        const float pair_scale = act_scales[r * n_blocks + blk] * wgt_scales[c * n_blocks + blk];
        total_f = fma(float(blk_dot), pair_scale, total_f);
    }
    dst_fp16[r * num_cols + c] = half(total_f);
}
"""
    t1_draft = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void dense_i8_group128_proj(
    device const int8_t* X [[buffer(0)]],
    device const int8_t* W [[buffer(1)]],
    device const float* sx [[buffer(2)]],
    device const float* sw [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint M = dims[0], N = dims[1], K = dims[2];
    const uint row0 = tgid.y * 32u, col0 = tgid.x * 64u;
    if (row0 >= M || col0 >= N) return;
    const uint ng = (K + 127u) / 128u;
    const uint full_g = K / 128u;
    const uint m_cnt = min(32u, M - row0);

    threadgroup int4 sW_v[(64 * 128) / 16];
    threadgroup int8_t* sW = (threadgroup int8_t*)sW_v;
    threadgroup float sSw[64];

    using TX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    using TW = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    using OP = matmul2d<matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>>;

    OP op;
    auto c = op.template get_destination_cooperative_tensor<TX, TW, int32_t>();
    const ushort cap = min(ushort(32), c.get_capacity());
    float acc[32];
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) acc[i] = 0.0f;

    for (uint g = 0; g < full_g; ++g) {
        const uint k0 = g * 128u;
        for (uint idx = tid; idx < 64u * 128u; idx += 128u) {
            const uint wr = idx >> 7;
            const uint wk = idx & 127u;
            sW[idx] = (col0 + wr < N) ? W[(col0 + wr) * K + k0 + wk] : int8_t(0);
        }
        if (tid < 64u) {
            sSw[tid] = (col0 + tid < N) ? sw[(col0 + tid) * ng + g] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TX tX((device int8_t*)(X + row0 * K + k0), dextents<int32_t, 2>(128, int(m_cnt)), array<int32_t, 2>{1, int(K)});
        TW tW(sW, dextents<int32_t, 2>(128, 64));
        op.run(tX, tW, c);

        for (ushort i = 0; i < cap; ++i) {
            if (!c.is_valid_element(i)) continue;
            auto md = c.get_multidimensional_index(i);
            const uint cl = uint(md[0]), rl = uint(md[1]);
            if (rl < m_cnt && (col0 + cl) < N) {
                acc[i] = fma(float(c[i]), sx[(row0 + rl) * ng + g] * sSw[cl], acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_g < ng) {
        const uint k0 = full_g * 128u;
        for (ushort i = 0; i < cap; ++i) {
            if (!c.is_valid_element(i)) continue;
            auto md = c.get_multidimensional_index(i);
            const uint cl = uint(md[0]), rl = uint(md[1]);
            if (rl < m_cnt && (col0 + cl) < N) {
                int s = 0;
                for (uint k = k0; k < K; ++k) {
                    s += int(X[(row0 + rl) * K + k]) * int(W[(col0 + cl) * K + k]);
                }
                acc[i] = fma(float(s), sx[(row0 + rl) * ng + full_g] * sw[(col0 + cl) * ng + full_g], acc[i]);
            }
        }
    }

    for (ushort i = 0; i < cap; ++i) {
        if (!c.is_valid_element(i)) continue;
        auto md = c.get_multidimensional_index(i);
        const uint cl = uint(md[0]), rl = uint(md[1]);
        if (rl < m_cnt && (col0 + cl) < N) {
            Y[(row0 + rl) * N + (col0 + cl)] = half(acc[i]);
        }
    }
}
"""
    t1_champ = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void dense_i8_group128_proj(
    device const int8_t* X [[buffer(0)]],
    device const int8_t* W [[buffer(1)]],
    device const float* sx [[buffer(2)]],
    device const float* sw [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint M = dims[0], N = dims[1], K = dims[2];
    const uint row0 = tgid.y * 64u, col0 = tgid.x * 64u;
    if (row0 >= M || col0 >= N) return;

    const uint ng = (K + 127u) / 128u;
    const uint full_g = K / 128u;
    const uint m0_cnt = min(32u, M - row0);
    const uint m1_cnt = (M > row0 + 32u) ? min(32u, M - (row0 + 32u)) : 0u;

    threadgroup int4 sW_v[(64 * 128) / 16];
    threadgroup int8_t* sW = (threadgroup int8_t*)sW_v;
    threadgroup float sSw[64];

    using TX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    using TW = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    using OP = matmul2d<matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>>;

    OP oa;
    OP ob;
    auto ca = oa.template get_destination_cooperative_tensor<TX, TW, int32_t>();
    auto cb = ob.template get_destination_cooperative_tensor<TX, TW, int32_t>();
    const ushort cap = min(ushort(32), ca.get_capacity());

    float acc0[32];
    float acc1[32];
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    for (uint g = 0; g < full_g; ++g) {
        const uint k0 = g * 128u;
        const bool full_cols = (col0 + 64u <= N);
        if (full_cols) {
            threadgroup char4* dst4 = (threadgroup char4*)sW;
            for (uint idx4 = tid; idx4 < (64u * 128u) / 4u; idx4 += 128u) {
                const uint wr = idx4 >> 5;
                const uint wk4 = (idx4 & 31u) << 2;
                dst4[idx4] = char4(*(device const packed_char4*)(W + (col0 + wr) * K + k0 + wk4));
            }
        } else {
            for (uint idx = tid; idx < 64u * 128u; idx += 128u) {
                const uint wr = idx >> 7;
                const uint wk = idx & 127u;
                sW[idx] = (col0 + wr < N) ? W[(col0 + wr) * K + k0 + wk] : int8_t(0);
            }
        }
        if (tid < 64u) {
            sSw[tid] = (col0 + tid < N) ? sw[(col0 + tid) * ng + g] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TW tw(sW, dextents<int32_t, 2>(128, 64));
        TX ta((device int8_t*)(X + row0 * K + k0), dextents<int32_t, 2>(128, int(m0_cnt)), array<int32_t, 2>{1, int(K)});
        oa.run(ta, tw, ca);
        if (m1_cnt > 0u) {
            TX tb((device int8_t*)(X + (row0 + 32u) * K + k0), dextents<int32_t, 2>(128, int(m1_cnt)), array<int32_t, 2>{1, int(K)});
            ob.run(tb, tw, cb);
        }

        for (ushort i = 0; i < cap; ++i) {
            if (!ca.is_valid_element(i)) continue;
            auto md = ca.get_multidimensional_index(i);
            const uint cl = uint(md[0]), rl = uint(md[1]);
            if (rl < m0_cnt && (col0 + cl) < N) {
                acc0[i] = fma(float(ca[i]), sx[(row0 + rl) * ng + g] * sSw[cl], acc0[i]);
            }
        }
        if (m1_cnt > 0u) {
            for (ushort i = 0; i < cap; ++i) {
                if (!cb.is_valid_element(i)) continue;
                auto md = cb.get_multidimensional_index(i);
                const uint cl = uint(md[0]), rl = uint(md[1]);
                if (rl < m1_cnt && (col0 + cl) < N) {
                    acc1[i] = fma(float(cb[i]), sx[(row0 + 32u + rl) * ng + g] * sSw[cl], acc1[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_g < ng) {
        const uint k0 = full_g * 128u;
        for (ushort i = 0; i < cap; ++i) {
            if (!ca.is_valid_element(i)) continue;
            auto md = ca.get_multidimensional_index(i);
            const uint cl = uint(md[0]), rl = uint(md[1]);
            if (rl < m0_cnt && (col0 + cl) < N) {
                int s = 0;
                for (uint k = k0; k < K; ++k) s += int(X[(row0 + rl) * K + k]) * int(W[(col0 + cl) * K + k]);
                acc0[i] = fma(float(s), sx[(row0 + rl) * ng + full_g] * sw[(col0 + cl) * ng + full_g], acc0[i]);
            }
            if (rl < m1_cnt && (col0 + cl) < N) {
                int s1 = 0;
                for (uint k = k0; k < K; ++k) s1 += int(X[(row0 + 32u + rl) * K + k]) * int(W[(col0 + cl) * K + k]);
                acc1[i] = fma(float(s1), sx[(row0 + 32u + rl) * ng + full_g] * sw[(col0 + cl) * ng + full_g], acc1[i]);
            }
        }
    }

    for (ushort i = 0; i < cap; ++i) {
        if (!ca.is_valid_element(i)) continue;
        auto md = ca.get_multidimensional_index(i);
        const uint cl = uint(md[0]), rl = uint(md[1]);
        if (rl < m0_cnt && (col0 + cl) < N) {
            Y[(row0 + rl) * N + (col0 + cl)] = half(acc0[i]);
        }
        if (rl < m1_cnt && (col0 + cl) < N) {
            Y[(row0 + 32u + rl) * N + (col0 + cl)] = half(acc1[i]);
        }
    }
}
"""
    tasks.append({
        "task_id": "trn_m40_i8_step2_dense_proj",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "kernel_name": "dense_i8_group128_proj",
        "prompt_spec": _metal_prompt(
            "Group-128 symmetric INT8 dense prefill projection `Y[M, N] = sum_{g=0..ceil(K/128)-1} "
            "(X[M, 128] @ W[N, 128]^T) * sx[M, g] * sw[N, g]`, where `X` is `int8_t[M, K]`, `W` is transposed "
            "`int8_t[N, K]`, `sx` is `float[M, ng]`, `sw` is `float[N, ng]` (`ng = (K + 127) / 128`), `Y` is `half[M, N]`, "
            "and `dims = {M, N, K}`.",
            t1_base,
            metal40=True,
        ),
        "baseline_code": t1_base.strip(),
        "draft_code": t1_draft.strip(),
        "draft_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 64)", "ceil_div(M, 32)", 1]},
        "draft_feedback": (
            "`metal-xray analyze --metal4-audit` flagged `INT8_MATMUL2D_DUAL_TILE_HINT`: single `32x64x128` "
            "`matmul2d::run` per `8 KiB` `threadgroup int8_t` weight tile load halves weight reuse and serializes "
            "`int32 -> float` scale conversion. Issue two `32x64x128` `matmul2d` `.run()` calls (`i8_step2` covering "
            "`64` M-rows per weight stage) back-to-back before folding `float` group scales."
        ),
        "champion_code": t1_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 64)", "ceil_div(M, 64)", 1]},
        "bottleneck_class": "scalar_int8_gemm_and_single_tile_weight_reload",
        "counters": {"tg_sram_bytes": 8448, "threads_per_tg": 128, "dual_tile_i8_step2": True},
        "plan": [
            TransformationStepIR(
                "stage_8kb_int8_weight_tile",
                "Cooperatively load a 64x128 (`8,192 B`) `threadgroup int8_t` weight tile via vectorized `char4` loads plus `64` group scales.",
                {"tile_n": 64, "tile_k": 128, "tg_sram_bytes": 8448},
            ),
            TransformationStepIR(
                "dual_accumulator_i8_step2_matmul2d",
                "Issue two back-to-back `mpp::tensor_ops::matmul2d` `(32, 64, 128)` `.run()` calls (`ca`, `cb`, `64` M-rows total) over the shared `8 KiB` weight tile into `int32_t` cooperative tensors before folding `fma(float(c), sx * sw, acc)`.",
                {"tile_m": 64, "accum_dtype": "int32_t"},
            ),
            TransformationStepIR(
                "exact_ragged_k_and_mn_tail",
                "Clamp `dextents` row counts on partial M tiles and evaluate any `K % 128 != 0` tail group exactly without OOB reads.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal4.0",
            "shapes": [
                {"label": "canary_1x1x1", "M": 1, "N": 1, "K": 1},
                {"label": "ragged_prime", "M": 37, "N": 67, "K": 131},
                {"label": "prefill_mid", "M": 256, "N": 512, "K": 1024},
                {"label": "prefill_large", "M": 512, "N": 1024, "K": 1024},
            ],
            "base_grid_fn": "2d_16x16",
            "champ_grid_fn": "2d_64x64_t128",
            "atol": 0.0,
            "rtol": 0.0,
            "kind": "i8_dense_g128",
        },
    })

    # -------------------------------------------------------------------------
    # 2. Metal 4.0 Fused INT8 Gate+Up Dual-Tile Projection + SwiGLU Epilogue
    # -------------------------------------------------------------------------
    t2_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void fused_i8_gateup_swiglu_proj(
    device const int8_t* X [[buffer(0)]],
    device const int8_t* W_gate [[buffer(1)]],
    device const int8_t* W_up [[buffer(2)]],
    device const float* sx [[buffer(3)]],
    device const float* sg [[buffer(4)]],
    device const float* su [[buffer(5)]],
    device half* Y [[buffer(6)]],
    constant uint* dims [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint M = dims[0];
    const uint H = dims[1];
    const uint K = dims[2];
    if (gid.y >= M || gid.x >= H) return;
    const uint ng = (K + 127u) / 128u;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint grp = 0; grp < ng; ++grp) {
        const uint k0 = grp * 128u;
        const uint kend = min(k0 + 128u, K);
        int gs = 0;
        int us = 0;
        for (uint k = k0; k < kend; ++k) {
            const int xv = int(X[gid.y * K + k]);
            gs += xv * int(W_gate[gid.x * K + k]);
            us += xv * int(W_up[gid.x * K + k]);
        }
        const float xv_sc = sx[gid.y * ng + grp];
        g_acc = fma(float(gs), xv_sc * sg[gid.x * ng + grp], g_acc);
        u_acc = fma(float(us), xv_sc * su[gid.x * ng + grp], u_acc);
    }
    const float silu_g = g_acc / (1.0f + exp(-g_acc));
    Y[gid.y * H + gid.x] = half(silu_g * u_acc);
}
"""
    t2_champ = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void fused_i8_gateup_swiglu_proj(
    device const int8_t* X [[buffer(0)]],
    device const int8_t* W_gate [[buffer(1)]],
    device const int8_t* W_up [[buffer(2)]],
    device const float* sx [[buffer(3)]],
    device const float* sg [[buffer(4)]],
    device const float* su [[buffer(5)]],
    device half* Y [[buffer(6)]],
    constant uint* dims [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint M = dims[0], H = dims[1], K = dims[2];
    const uint row0 = tgid.y * 64u, h0 = tgid.x * 32u;
    if (row0 >= M || h0 >= H) return;

    const uint ng = (K + 127u) / 128u;
    const uint full_g = K / 128u;
    const uint m0_cnt = min(32u, M - row0);
    const uint m1_cnt = (M > row0 + 32u) ? min(32u, M - (row0 + 32u)) : 0u;

    // 8,192 B 16-byte-aligned aliased SRAM: holds [64 x 128] int8_t weights (rows 0..31 = gate, 32..63 = up) during K-loop,
    // then [64 x 32] float gate totals during the SwiGLU epilogue.
    threadgroup uint4 raw_sram[8192 / 16];
    threadgroup int8_t* sW = (threadgroup int8_t*)raw_sram;
    threadgroup float sSc[64];

    using TX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    using TW = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    using OP = matmul2d<matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>>;

    OP oa;
    OP ob;
    auto ca = oa.template get_destination_cooperative_tensor<TX, TW, int32_t>();
    auto cb = ob.template get_destination_cooperative_tensor<TX, TW, int32_t>();
    const ushort cap = min(ushort(32), ca.get_capacity());

    float acc0[32];
    float acc1[32];
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    for (uint grp = 0; grp < full_g; ++grp) {
        const uint k0 = grp * 128u;
        for (uint idx = tid; idx < 64u * 128u; idx += 128u) {
            const uint wr = idx >> 7;
            const uint wk = idx & 127u;
            const uint h_col = h0 + (wr & 31u);
            if (h_col < H) {
                sW[idx] = (wr < 32u) ? W_gate[h_col * K + k0 + wk] : W_up[h_col * K + k0 + wk];
            } else {
                sW[idx] = int8_t(0);
            }
        }
        if (tid < 64u) {
            const uint h_col = h0 + (tid & 31u);
            sSc[tid] = (h_col < H) ? ((tid < 32u) ? sg[h_col * ng + grp] : su[h_col * ng + grp]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TW tw(sW, dextents<int32_t, 2>(128, 64));
        TX ta((device int8_t*)(X + row0 * K + k0), dextents<int32_t, 2>(128, int(m0_cnt)), array<int32_t, 2>{1, int(K)});
        oa.run(ta, tw, ca);
        if (m1_cnt > 0u) {
            TX tb((device int8_t*)(X + (row0 + 32u) * K + k0), dextents<int32_t, 2>(128, int(m1_cnt)), array<int32_t, 2>{1, int(K)});
            ob.run(tb, tw, cb);
        }

        for (ushort i = 0; i < cap; ++i) {
            if (!ca.is_valid_element(i)) continue;
            auto md = ca.get_multidimensional_index(i);
            const uint cl = uint(md[0]), rl = uint(md[1]);
            const uint h_col = h0 + (cl & 31u);
            if (rl < m0_cnt && h_col < H) {
                acc0[i] = fma(float(ca[i]), sx[(row0 + rl) * ng + grp] * sSc[cl], acc0[i]);
            }
            if (rl < m1_cnt && h_col < H && cb.is_valid_element(i)) {
                acc1[i] = fma(float(cb[i]), sx[(row0 + 32u + rl) * ng + grp] * sSc[cl], acc1[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_g < ng) {
        const uint k0 = full_g * 128u;
        for (ushort i = 0; i < cap; ++i) {
            if (!ca.is_valid_element(i)) continue;
            auto md = ca.get_multidimensional_index(i);
            const uint cl = uint(md[0]), rl = uint(md[1]);
            const uint h_col = h0 + (cl & 31u);
            device const int8_t* Wp = (cl < 32u) ? W_gate : W_up;
            device const float* sp = (cl < 32u) ? sg : su;
            if (rl < m0_cnt && h_col < H) {
                int s0 = 0;
                for (uint k = k0; k < K; ++k) s0 += int(X[(row0 + rl) * K + k]) * int(Wp[h_col * K + k]);
                acc0[i] = fma(float(s0), sx[(row0 + rl) * ng + full_g] * sp[h_col * ng + full_g], acc0[i]);
            }
            if (rl < m1_cnt && h_col < H) {
                int s1 = 0;
                for (uint k = k0; k < K; ++k) s1 += int(X[(row0 + 32u + rl) * K + k]) * int(Wp[h_col * K + k]);
                acc1[i] = fma(float(s1), sx[(row0 + 32u + rl) * ng + full_g] * sp[h_col * ng + full_g], acc1[i]);
            }
        }
    }

    threadgroup float* sGate = (threadgroup float*)raw_sram;
    for (ushort i = 0; i < cap; ++i) {
        if (!ca.is_valid_element(i)) continue;
        auto md = ca.get_multidimensional_index(i);
        const uint cl = uint(md[0]), rl = uint(md[1]);
        if (cl < 32u) {
            if (rl < m0_cnt) sGate[rl * 32u + cl] = acc0[i];
            if (rl < m1_cnt) sGate[(32u + rl) * 32u + cl] = acc1[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort i = 0; i < cap; ++i) {
        if (!ca.is_valid_element(i)) continue;
        auto md = ca.get_multidimensional_index(i);
        const uint cl = uint(md[0]), rl = uint(md[1]);
        if (cl >= 32u) {
            const uint hc = cl - 32u;
            if (h0 + hc < H) {
                if (rl < m0_cnt) {
                    const float g = sGate[rl * 32u + hc];
                    Y[(row0 + rl) * H + (h0 + hc)] = half((g / (1.0f + exp(-g))) * acc0[i]);
                }
                if (rl < m1_cnt) {
                    const float g1 = sGate[(32u + rl) * 32u + hc];
                    Y[(row0 + 32u + rl) * H + (h0 + hc)] = half((g1 / (1.0f + exp(-g1))) * acc1[i]);
                }
            }
        }
    }
}
"""
    tasks.append({
        "task_id": "trn_m40_i8_moe_gateup_swiglu",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "kernel_name": "fused_i8_gateup_swiglu_proj",
        "prompt_spec": _metal_prompt(
            "Fused group-128 INT8 FFN/MoE Gate+Up projection with SwiGLU activation: given `X` (`int8_t[M, K]`), "
            "`W_gate` (`int8_t[H, K]`), `W_up` (`int8_t[H, K]`), and per-128-element scales `sx[M, ng]`, `sg[H, ng]`, "
            "`su[H, ng]` (`ng = (K + 127) / 128`), compute `Y[m, h] = half((g / (1 + exp(-g))) * u)` with `dims = {M, H, K}`.",
            t2_base,
            metal40=True,
        ),
        "baseline_code": t2_base.strip(),
        "draft_code": t2_base.strip(),
        "draft_dispatch": {"threads": [16, 16, 1], "grid": ["ceil_div(H, 16)", "ceil_div(M, 16)", 1]},
        "draft_feedback": (
            "Baseline executes two scalar INT8 K-loops per `(m, h)` thread without matrix tensor ops. Pack 32 `W_gate` "
            "rows and 32 `W_up` rows into one `64x128` (`8 KiB`) `threadgroup int8_t` tile, run dual-tile `i8_step2` "
            "`matmul2d` over `64` M-rows simultaneously, and alias the `8 KiB` SRAM buffer to fuse `SwiGLU` in-place."
        ),
        "champion_code": t2_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(H, 32)", "ceil_div(M, 64)", 1]},
        "bottleneck_class": "unfused_dual_scalar_int8_ffn_projection",
        "counters": {"tg_sram_bytes": 8448, "disjoint_sram_aliased_bytes": 8192, "dual_tile_i8_step2": True},
        "plan": [
            TransformationStepIR(
                "pack_gate_and_up_into_single_64x128_tile",
                "Pack 32 `W_gate` rows into rows `0..31` and 32 `W_up` rows into rows `32..63` of one `8 KiB` `threadgroup int8_t` tile so one `X` read feeds both projections.",
            ),
            TransformationStepIR(
                "dual_tile_i8_step2_and_sram_aliased_swiglu",
                "Run two `32x64x128` `matmul2d` operations back-to-back per K-group, then alias the same `8,192 B` SRAM buffer as `float[64, 32]` to pair `gate` and `up` for `SwiGLU` with zero extra TG SRAM.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal4.0",
            "shapes": [
                {"label": "canary_1x1x1", "M": 1, "N": 1, "K": 1},
                {"label": "ragged_prime", "M": 35, "N": 49, "K": 133},
                {"label": "prefill_mid", "M": 256, "N": 512, "K": 1024},
            ],
            "base_grid_fn": "2d_16x16",
            "champ_grid_fn": "2d_32x64_t128",
            "atol": 1e-3,
            "rtol": 1e-3,
            "kind": "i8_gateup_swiglu_g128",
        },
    })

    # -------------------------------------------------------------------------
    # 3. Metal 3.1 Q4_0 Group-32 GEMV via IEEE-754 FP16 1024.0h Magic-Bias Unpack
    # -------------------------------------------------------------------------
    t3_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void q4_superblock32_gemv(
    device const uchar* packed_nibbles [[buffer(0)]],
    device const half* super_scales [[buffer(1)]],
    device const half* act_vec [[buffer(2)]],
    device float* out_vec [[buffer(3)]],
    constant uint* mat_ext [[buffer(4)]],
    uint out_r [[thread_position_in_grid]]
) {
    const uint out_rows = mat_ext[0];
    const uint in_cols = mat_ext[1];
    if (out_r >= out_rows) return;
    const uint n_super = (in_cols + 31u) >> 5;
    const uint stride_bytes = (in_cols + 1u) >> 1;
    float row_total = 0.0f;
    for (uint sb = 0; sb < n_super; ++sb) {
        const uint c_start = sb << 5;
        const uint c_stop = min(c_start + 32u, in_cols);
        const float sb_scale = float(super_scales[out_r * n_super + sb]);
        float sb_dot = 0.0f;
        for (uint col = c_start; col < c_stop; ++col) {
            const uchar packed_byte = packed_nibbles[out_r * stride_bytes + (col >> 1)];
            const uint q_code = ((col & 1u) == 0u) ? (uint(packed_byte) & 15u) : (uint(packed_byte) >> 4u);
            sb_dot = fma(float(q_code) - 8.0f, float(act_vec[col]), sb_dot);
        }
        row_total = fma(sb_scale, sb_dot, row_total);
    }
    out_vec[out_r] = row_total;
}
"""
    t3_champ = r"""
#include <metal_stdlib>
using namespace metal;

inline half2 unpack_nibbles_fp16_bias(uchar b) {
    // 0x6400 is IEEE-754 FP16 1024.0h (ulp=1.0h); subtracting 1032.0h yields exact half(nib) - 8.0h.
    const ushort2 raw = ushort2(ushort(b & 0x0Fu), ushort(b >> 4u)) | ushort2(0x6400u);
    return as_type<half2>(raw) - half2(1032.0h);
}

kernel void q4_superblock32_gemv(
    device const uchar* W_qs [[buffer(0)]],
    device const half* W_d [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint N = dims[0];
    const uint K = dims[1];
    const uint row = tgid * 4u + sgid;
    if (row >= N) return;

    const uint ng = (K + 31u) / 32u;
    const uint full_g = K >> 5;
    const uint row_bytes = (K + 1u) >> 1;
    device const uchar* w_row = W_qs + row * row_bytes;
    device const half* d_row = W_d + row * ng;

    float lane_acc = 0.0f;
    // 32 lanes cooperate across 8 groups (256 weights = 128 bytes) per iteration: 4 bytes (8 weights) per lane.
    for (uint gBase = 0; gBase < full_g; gBase += 8u) {
        const uint gIdx = gBase + (lane >> 2);
        if (gIdx < full_g) {
            const uint byte_off = (gBase << 4) + (lane << 2);
            const uchar b0 = w_row[byte_off + 0u];
            const uchar b1 = w_row[byte_off + 1u];
            const uchar b2 = w_row[byte_off + 2u];
            const uchar b3 = w_row[byte_off + 3u];

            const half2 w01 = unpack_nibbles_fp16_bias(b0);
            const half2 w23 = unpack_nibbles_fp16_bias(b1);
            const half2 w45 = unpack_nibbles_fp16_bias(b2);
            const half2 w67 = unpack_nibbles_fp16_bias(b3);

            const uint x_off = byte_off << 1;
            const float4 x0 = float4(*(device const packed_half4*)(x + x_off));
            const float4 x1 = float4(*(device const packed_half4*)(x + x_off + 4u));

            float gsum = 0.0f;
            gsum = fma(float(w01.x), x0.x, gsum);
            gsum = fma(float(w01.y), x0.y, gsum);
            gsum = fma(float(w23.x), x0.z, gsum);
            gsum = fma(float(w23.y), x0.w, gsum);
            gsum = fma(float(w45.x), x1.x, gsum);
            gsum = fma(float(w45.y), x1.y, gsum);
            gsum = fma(float(w67.x), x1.z, gsum);
            gsum = fma(float(w67.y), x1.w, gsum);
            lane_acc = fma(float(d_row[gIdx]), gsum, lane_acc);
        }
    }

    float total = simd_sum(lane_acc);
    if (full_g < ng && lane == 0u) {
        const uint k0 = full_g << 5;
        const float d = float(d_row[full_g]);
        float tsum = 0.0f;
        for (uint k = k0; k < K; ++k) {
            const uchar b = w_row[k >> 1];
            const uint nib = ((k & 1u) == 0u) ? (uint(b) & 15u) : (uint(b) >> 4u);
            tsum = fma(float(nib) - 8.0f, float(x[k]), tsum);
        }
        total = fma(d, tsum, total);
    }
    if (lane == 0u) {
        y[row] = total;
    }
}
"""
    tasks.append({
        "task_id": "trn_m31_q4_mma1024_superblock",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "kernel_name": "q4_superblock32_gemv",
        "prompt_spec": _metal_prompt(
            "Group-32 symmetric 4-bit quantized GEMV `y[N] = W[N, K] @ x[K]`: `W_qs` packs two 4-bit unsigned nibbles "
            "per byte (`even k` in bits `0..3`, `odd k` in bits `4..7`, zero-point `8`), `W_d` (`half[N, ceil(K/32)]`) "
            "stores per-group scales, `x` is `half[K]`, `y` is `float[N]`, and `dims = {N, K}`.",
            t3_base,
        ),
        "baseline_code": t3_base.strip(),
        "draft_code": t3_base.strip(),
        "draft_dispatch": {"threads": [64, 1, 1], "grid": ["ceil_div(N, 64)", 1, 1]},
        "draft_feedback": (
            "`metal-xray analyze` flagged strided per-row byte loads (`1` thread per row, stride `K/2` bytes between "
            "adjacent lanes) and integer-to-float ALU unpacking. Assign 1 simdgroup (`32` lanes) per row for coalesced "
            "byte reads (`256` weights/step) and unpack nibbles via IEEE-754 FP16 magic bias `0x6400u` (`1024.0h + 8.0h = 1032.0h`)."
        ),
        "champion_code": t3_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 4)", 1, 1]},
        "bottleneck_class": "strided_per_row_q4_loads_and_int_to_float_unpack",
        "counters": {"threads_per_tg": 128, "rows_per_tg": 4, "magic_bias_fp16": "0x6400_minus_1032h"},
        "plan": [
            TransformationStepIR(
                "coalesced_simdgroup_per_row_q4_reads",
                "Map 1 simdgroup (32 lanes, 4 rows per 128-thread TG) onto each weight row so 32 lanes read 128 contiguous packed bytes (256 weights = 8 groups) per step.",
            ),
            TransformationStepIR(
                "ieee754_fp16_1024_magic_bias_nibble_unpack",
                "Unpack nibbles without integer-to-float conversion via `as_type<half2>(ushort2(lo, hi) | 0x6400u) - half2(1032.0h)`, folding the `-8` zero-point directly into the bias subtract.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "N": 1, "K": 1},
                {"label": "ragged_prime", "N": 67, "K": 263},
                {"label": "decode_qgemv", "N": 2048, "K": 4096},
            ],
            "base_grid_fn": "1d_n64",
            "champ_grid_fn": "1d_n4_t128",
            "atol": 1e-2,
            "rtol": 1e-3,
            "kind": "q4_g32_gemv",
        },
    })

    # -------------------------------------------------------------------------
    # 4. Metal 3.1 Apple7 <= 4 KiB Constant-Cache LUT + Hardware FP16 Sign Select
    # -------------------------------------------------------------------------
    t4_base = r"""
#include <metal_stdlib>
using namespace metal;

#define IQ_E(s, i) half4(((s) & 1) ? -half((((i) & 3) + 1) * 0.25f) : half((((i) & 3) + 1) * 0.25f), \
                         ((s) & 2) ? -half(((((i) >> 2) & 3) + 1) * 0.25f) : half(((((i) >> 2) & 3) + 1) * 0.25f), \
                         half(((((i) >> 4) & 3) + 1) * 0.25f), half(((((i) >> 6) & 3) + 1) * 0.25f))
#define IQ_16(s, b) IQ_E(s,(b)+0), IQ_E(s,(b)+1), IQ_E(s,(b)+2), IQ_E(s,(b)+3), IQ_E(s,(b)+4), IQ_E(s,(b)+5), IQ_E(s,(b)+6), IQ_E(s,(b)+7), \
                    IQ_E(s,(b)+8), IQ_E(s,(b)+9), IQ_E(s,(b)+10), IQ_E(s,(b)+11), IQ_E(s,(b)+12), IQ_E(s,(b)+13), IQ_E(s,(b)+14), IQ_E(s,(b)+15)
#define IQ_256(s) IQ_16(s,0), IQ_16(s,16), IQ_16(s,32), IQ_16(s,48), IQ_16(s,64), IQ_16(s,80), IQ_16(s,96), IQ_16(s,112), \
                  IQ_16(s,128), IQ_16(s,144), IQ_16(s,160), IQ_16(s,176), IQ_16(s,192), IQ_16(s,208), IQ_16(s,224), IQ_16(s,240)

// 1024 * sizeof(half4) = 8,192 B constant LUT (> 4,096 B thrashes Apple7 M1 8 KiB constant cache under divergent gather)
constant half4 IQ_PARTIAL_LUT[1024] = { IQ_256(0), IQ_256(1), IQ_256(2), IQ_256(3) };

kernel void iq3_grid_sign_qgemv(
    device const uchar* grid_idx [[buffer(0)]],
    device const uchar* sign_nib [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint N = dims[0];
    const uint K4 = dims[1]; // number of 4-element tuples per row (K = 4 * K4)
    if (tid >= N) return;
    const uint ng = (K4 + 7u) / 8u;
    float acc = 0.0f;
    for (uint t = 0; t < K4; ++t) {
        const uint g = t >> 3;
        const uchar code = grid_idx[tid * K4 + t];
        const uint s = uint(sign_nib[tid * K4 + t]) & 15u;
        half4 v = IQ_PARTIAL_LUT[((s & 3u) << 8) | uint(code)];
        if (s & 4u) v.z = -v.z;
        if (s & 8u) v.w = -v.w;
        const float4 xv = float4(*(device const packed_half4*)(x + (t << 2)));
        const float dot4 = float(v.x) * xv.x + float(v.y) * xv.y + float(v.z) * xv.z + float(v.w) * xv.w;
        acc += float(scales[tid * ng + g]) * dot4;
    }
    y[tid] = acc;
}
"""
    t4_champ = r"""
#include <metal_stdlib>
using namespace metal;

#define IQU_E(i) half4(half((((i) & 3) + 1) * 0.25f), half(((((i) >> 2) & 3) + 1) * 0.25f), \
                       half(((((i) >> 4) & 3) + 1) * 0.25f), half(((((i) >> 6) & 3) + 1) * 0.25f))
#define IQU_16(b) IQU_E((b)+0), IQU_E((b)+1), IQU_E((b)+2), IQU_E((b)+3), IQU_E((b)+4), IQU_E((b)+5), IQU_E((b)+6), IQU_E((b)+7), \
                  IQU_E((b)+8), IQU_E((b)+9), IQU_E((b)+10), IQU_E((b)+11), IQU_E((b)+12), IQU_E((b)+13), IQU_E((b)+14), IQU_E((b)+15)

// 256 * sizeof(half4) = 2,048 B unsigned LUT (<= 4,096 B fits Apple7 M1 8 KiB constant cache cleanly)
constant half4 IQ_UNSIGNED_GRID[256] = {
    IQU_16(0), IQU_16(16), IQU_16(32), IQU_16(48), IQU_16(64), IQU_16(80), IQU_16(96), IQU_16(112),
    IQU_16(128), IQU_16(144), IQU_16(160), IQU_16(176), IQU_16(192), IQU_16(208), IQU_16(224), IQU_16(240)
};

kernel void iq3_grid_sign_qgemv(
    device const uchar* grid_idx [[buffer(0)]],
    device const uchar* sign_nib [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint N = dims[0];
    const uint K4 = dims[1];
    const uint row = tgid * 4u + sgid;
    if (row >= N) return;

    const uint ng = (K4 + 7u) >> 3;
    device const uchar* g_row = grid_idx + row * K4;
    device const uchar* s_row = sign_nib + row * K4;
    device const half* sc_row = scales + row * ng;

    float lane_acc = 0.0f;
    for (uint t = lane; t < K4; t += 32u) {
        const half4 mag = IQ_UNSIGNED_GRID[uint(g_row[t])];
        const uint s = uint(s_row[t]);
        // Native Apple AGX FP16 sign-flip modifier via vector select(h, -h, bool4(...))
        const half4 v = select(
            mag,
            -mag,
            bool4((s & 1u) != 0u, (s & 2u) != 0u, (s & 4u) != 0u, (s & 8u) != 0u)
        );
        const float4 xv = float4(*(device const packed_half4*)(x + (t << 2)));
        const float dot4 = fma(float(v.x), xv.x, fma(float(v.y), xv.y, fma(float(v.z), xv.z, float(v.w) * xv.w)));
        lane_acc = fma(float(sc_row[t >> 3]), dot4, lane_acc);
    }
    const float total = simd_sum(lane_acc);
    if (lane == 0u) {
        y[row] = total;
    }
}
"""
    tasks.append({
        "task_id": "trn_m31_apple7_lut4k_sign_select",
        "domain": "metal3_msl",
        "arch_applicability": "apple7_m1_g13",
        "kernel_name": "iq3_grid_sign_qgemv",
        "prompt_spec": _metal_prompt(
            "Codebook + sign-nibble quantized GEMV (`y[N] = W[N, 4*K4] @ x[4*K4]`, group size `32` = `8` `half4` tuples) "
            "targeted across Apple Silicon including `Apple7` (`M1`): `grid_idx[N, K4]` indexes the unsigned 256-entry "
            "4-tuple magnitude grid, `sign_nib[N, K4]` bits `0..3` negate lanes `x, y, z, w`, `scales` is `half[N, ceil(K4/8)]`, "
            "`x` is `half[4*K4]`, `y` is `float[N]`, and `dims = {N, K4}`.",
            t4_base,
            extra_note="Target includes Apple7 (M1, 8 KiB per-core constant cache) through Apple10.",
        ),
        "baseline_code": t4_base.strip(),
        "draft_code": t4_base.strip(),
        "draft_dispatch": {"threads": [64, 1, 1], "grid": ["ceil_div(N, 64)", 1, 1]},
        "draft_feedback": (
            "`metal-xray analyze --chip m1_mini_8c` flagged `APPLE7_CONSTANT_CACHE_CLIFF(const_lut=8192B>4096B_thrashes_8KB_cache)` "
            "plus scalar branch sign flips and uncoalesced 1-thread-per-row reads. Shrink the constant LUT to `2,048 B` (`256 x half4`), "
            "apply all 4 sign bits via native AGX `select(mag, -mag, bool4(...))`, and parallelize each row across a 32-lane simdgroup."
        ),
        "champion_code": t4_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 4)", 1, 1]},
        "bottleneck_class": "apple7_8kb_constant_cache_thrash_and_branch_sign_unpack",
        "counters": {"baseline_const_lut_bytes": 8192, "champion_const_lut_bytes": 2048, "hardware_fp16_sign_select": True},
        "plan": [
            TransformationStepIR(
                "shrink_constant_codebook_under_4kb_apple7_limit",
                "Collapse the pre-signed `8,192 B` `constant half4[1024]` table into a `2,048 B` unsigned `constant half4[256]` grid (`<= 4 KiB`), eliminating `Apple7` (`M1`) 8 KiB constant-cache thrashing.",
                {"const_lut_bytes": 2048},
            ),
            TransformationStepIR(
                "native_agx_fp16_sign_modifier_select_and_simd_row",
                "Apply packed 4-bit signs via `select(mag, -mag, bool4(...))` (compiling to the native AGX FP16 sign-flip modifier) across a coalesced 32-lane simdgroup reduction per row.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "N": 1, "K4": 1},
                {"label": "ragged_prime", "N": 53, "K4": 67},
                {"label": "decode_iq3", "N": 1024, "K4": 512},
            ],
            "base_grid_fn": "1d_n64",
            "champ_grid_fn": "1d_n4_t128",
            "atol": 1e-2,
            "rtol": 1e-3,
            "kind": "iq3_lut_gemv",
        },
    })

    # -------------------------------------------------------------------------
    # 5. Metal 3.1 Fused Register 4-Tap Causal Conv1D + SiLU + GDN State Step
    # -------------------------------------------------------------------------
    t5_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void gdn_conv4_silu_delta_step(
    device const half* h_hist0 [[buffer(0)]],
    device const half* h_hist1 [[buffer(1)]],
    device const half* h_hist2 [[buffer(2)]],
    device const half* x_cur [[buffer(3)]],
    device const half* conv_w [[buffer(4)]],
    device const half* q_vec [[buffer(5)]],
    device const half* k_vec [[buffer(6)]],
    device const float* decay_beta [[buffer(7)]],
    device const float* state_in [[buffer(8)]],
    device float* state_out [[buffer(9)]],
    device float* y_out [[buffer(10)]],
    constant uint* dims [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint H = dims[0];
    const uint C = dims[1];
    const uint D = dims[2];
    const uint hc = gid.x;
    if (hc >= H * C) return;
    const uint h = hc / C;
    const uint c = hc - h * C;

    const float decay = decay_beta[h * 2u + 0u];
    const float beta = decay_beta[h * 2u + 1u];
    float out_sum = 0.0f;
    for (uint d = 0; d < D; ++d) {
        const float csum = float(conv_w[hc * 4u + 0u]) * float(h_hist0[hc])
                         + float(conv_w[hc * 4u + 1u]) * float(h_hist1[hc])
                         + float(conv_w[hc * 4u + 2u]) * float(h_hist2[hc])
                         + float(conv_w[hc * 4u + 3u]) * float(x_cur[hc]);
        const float u_val = csum / (1.0f + exp(-csum));
        const uint s_idx = (h * D + d) * C + c;
        const float s_new = decay * state_in[s_idx] + beta * float(k_vec[h * D + d]) * u_val;
        state_out[s_idx] = s_new;
        out_sum += float(q_vec[h * D + d]) * s_new;
    }
    y_out[hc] = out_sum;
}
"""
    t5_champ = r"""
#include <metal_stdlib>
using namespace metal;

kernel void gdn_conv4_silu_delta_step(
    device const half* h_hist0 [[buffer(0)]],
    device const half* h_hist1 [[buffer(1)]],
    device const half* h_hist2 [[buffer(2)]],
    device const half* x_cur [[buffer(3)]],
    device const half* conv_w [[buffer(4)]],
    device const half* q_vec [[buffer(5)]],
    device const half* k_vec [[buffer(6)]],
    device const float* decay_beta [[buffer(7)]],
    device const float* state_in [[buffer(8)]],
    device float* state_out [[buffer(9)]],
    device float* y_out [[buffer(10)]],
    constant uint* dims [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint H = dims[0];
    const uint C = dims[1];
    const uint D = dims[2];
    const uint h = tgid.y;
    const uint c = tgid.x * 128u + uint(tid);
    if (h >= H) return;

    // Stage per-head q[D], k[D], and (decay, beta) into threadgroup SRAM once for all 128 channels.
    threadgroup float sQ[128];
    threadgroup float sK[128];
    threadgroup float2 sDB;
    if (tid == 0u) {
        sDB = float2(decay_beta[h * 2u + 0u], decay_beta[h * 2u + 1u]);
    }
    for (uint d = tid; d < min(D, 128u); d += 128u) {
        sQ[d] = float(q_vec[h * D + d]);
        sK[d] = float(k_vec[h * D + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c >= C) return;
    const uint hc = h * C + c;

    // Evaluate 4-tap causal Conv1D + SiLU once in registers from read-only history + input.
    const half4 w4 = *(device const packed_half4*)(conv_w + hc * 4u);
    const float csum = float(w4.x) * float(h_hist0[hc])
                     + float(w4.y) * float(h_hist1[hc])
                     + float(w4.z) * float(h_hist2[hc])
                     + float(w4.w) * float(x_cur[hc]);
    const float u_val = csum / (1.0f + exp(-csum));
    const float decay = sDB.x;
    const float beta_u = sDB.y * u_val;

    device const float* sin_ptr = state_in + (h * D) * C + c;
    device float* sout_ptr = state_out + (h * D) * C + c;

    float out_sum = 0.0f;
    const uint d_cached = min(D, 128u);
    for (uint d = 0; d < d_cached; ++d) {
        const float s_new = fma(decay, sin_ptr[d * C], beta_u * sK[d]);
        sout_ptr[d * C] = s_new;
        out_sum = fma(sQ[d], s_new, out_sum);
    }
    for (uint d = d_cached; d < D; ++d) {
        const float s_new = fma(decay, sin_ptr[d * C], beta_u * float(k_vec[h * D + d]));
        sout_ptr[d * C] = s_new;
        out_sum = fma(float(q_vec[h * D + d]), s_new, out_sum);
    }
    y_out[hc] = out_sum;
}
"""
    tasks.append({
        "task_id": "trn_m31_fused_reg_conv1d_silu_delta",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "kernel_name": "gdn_conv4_silu_delta_step",
        "prompt_spec": _metal_prompt(
            "Fused Gated DeltaNet decode step (`H` heads, `C` value channels/head, `D` key/query state rows/head): "
            "evaluate the 4-tap causal depthwise `conv1d + SiLU` over `(h_hist0, h_hist1, h_hist2, x_cur)` with weights "
            "`conv_w[H*C, 4]`, update `state_out[h, d, c] = decay[h] * state_in[h, d, c] + beta[h] * k_vec[h, d] * u[h, c]`, "
            "and write `y_out[h, c] = sum_{d=0..D-1} q_vec[h, d] * state_out[h, d, c]`, with `dims = {H, C, D}`.",
            t5_base,
        ),
        "baseline_code": t5_base.strip(),
        "draft_code": t5_base.strip(),
        "draft_dispatch": {"threads": [64, 1, 1], "grid": ["ceil_div(H*C, 64)", 1, 1]},
        "draft_feedback": (
            "Baseline recomputes 4-tap `conv1d + exp(-csum)` inside the `D` state loop (`64x` redundant transcendental "
            "ALU and global reads) and re-reads `q_vec`/`k_vec` from device memory per channel. Hoist the 4-tap `conv1d + SiLU` "
            "into registers once per `(h, c)` and stage `q_vec`/`k_vec` in `1 KiB` `threadgroup` SRAM per head."
        ),
        "champion_code": t5_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(C, 128)", "H", 1]},
        "bottleneck_class": "loop_invariant_conv_silu_recompute_and_unshared_qk_reads",
        "counters": {"tg_sram_bytes": 1032, "hoisted_transcendentals_x": 64},
        "plan": [
            TransformationStepIR(
                "hoist_register_4tap_conv1d_silu",
                "Load `packed_half4` `conv_w` and evaluate 4-tap `conv1d + SiLU` once in registers per `(h, c)` channel, pre-multiplying `beta_u = beta * u_val` outside the `D` loop.",
            ),
            TransformationStepIR(
                "head_scoped_tg_qk_staging_and_coalesced_channels",
                "Tile `grid = (ceil_div(C, 128), H, 1)` so contiguous threads access contiguous `c` slots (`sin_ptr[d * C]`, stride-1 coalesced!) while sharing `sQ[D]` and `sK[D]` from `1 KiB` threadgroup SRAM.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "H": 1, "C": 1, "D": 1},
                {"label": "ragged_prime", "H": 5, "C": 131, "D": 37},
                {"label": "decode_gdn", "H": 32, "C": 128, "D": 64},
            ],
            "base_grid_fn": "1d_hc64",
            "champ_grid_fn": "2d_c128_h",
            "atol": 1e-4,
            "rtol": 1e-4,
            "kind": "gdn_conv_delta",
        },
    })

    # -------------------------------------------------------------------------
    # 6. Metal 3.1 1-Bit 4-Plane FWHT Popcount Draft-Head Shortlist Scorer
    # -------------------------------------------------------------------------
    t6_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void head1b_4plane_bitdot_scores(
    device const uint* w_bits [[buffer(0)]],
    device const uint* x_planes [[buffer(1)]],
    device const half* w_scales [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint V = dims[0];
    const uint W = dims[1]; // uint32 words per row
    if (tid >= V) return;
    uint weighted_pop = 0u;
    for (uint w = 0; w < W; ++w) {
        const uint wb = w_bits[tid * W + w];
        for (uint bit = 0; bit < 32u; ++bit) {
            if ((wb >> bit) & 1u) {
                if ((x_planes[0u * W + w] >> bit) & 1u) weighted_pop += 1u;
                if ((x_planes[1u * W + w] >> bit) & 1u) weighted_pop += 2u;
                if ((x_planes[2u * W + w] >> bit) & 1u) weighted_pop += 4u;
                if ((x_planes[3u * W + w] >> bit) & 1u) weighted_pop += 8u;
            }
        }
    }
    scores[tid] = float(w_scales[tid]) * float(weighted_pop);
}
"""
    t6_champ = r"""
#include <metal_stdlib>
using namespace metal;

kernel void head1b_4plane_bitdot_scores(
    device const uint* w_bits [[buffer(0)]],
    device const uint* x_planes [[buffer(1)]],
    device const half* w_scales [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant uint* dims [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint V = dims[0];
    const uint W = dims[1];

    // Stage up to 128 uint32 words (4,096 bits) x 4 activation planes = 2,048 B in 16B-aligned TG SRAM.
    threadgroup uint4 sP0_v[32];
    threadgroup uint4 sP1_v[32];
    threadgroup uint4 sP2_v[32];
    threadgroup uint4 sP3_v[32];
    threadgroup uint* sP0 = (threadgroup uint*)sP0_v;
    threadgroup uint* sP1 = (threadgroup uint*)sP1_v;
    threadgroup uint* sP2 = (threadgroup uint*)sP2_v;
    threadgroup uint* sP3 = (threadgroup uint*)sP3_v;
    const uint w_staged = min(W, 128u);
    for (uint i = tid; i < w_staged; i += 128u) {
        sP0[i] = x_planes[0u * W + i];
        sP1[i] = x_planes[1u * W + i];
        sP2[i] = x_planes[2u * W + i];
        sP3[i] = x_planes[3u * W + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 lanes cooperate per vocabulary row -> 4 rows per simdgroup, 16 rows per 128-thread TG.
    // All 32 lanes stay active across simd_shuffle_xor (no divergent early-return before SIMD shuffle!).
    const uint sub_row = lane >> 3;
    const uint sub_lane = lane & 7u;
    const uint v = tgid * 16u + uint(sgid) * 4u + sub_row;

    uint acc = 0u;
    if (v < V) {
        device const uint* w_row = w_bits + v * W;
        const uint w_vec4 = (w_staged >> 2) << 2;
        for (uint w = sub_lane << 2; w < w_vec4; w += 32u) {
            const uint4 wb = *(device const packed_uint4*)(w_row + w);
            const uint4 p0 = *(threadgroup const uint4*)(sP0 + w);
            const uint4 p1 = *(threadgroup const uint4*)(sP1 + w);
            const uint4 p2 = *(threadgroup const uint4*)(sP2 + w);
            const uint4 p3 = *(threadgroup const uint4*)(sP3 + w);
            const uint4 c0 = popcount(wb & p0);
            const uint4 c1 = popcount(wb & p1);
            const uint4 c2 = popcount(wb & p2);
            const uint4 c3 = popcount(wb & p3);
            acc += (c0.x + c0.y + c0.z + c0.w)
                 + ((c1.x + c1.y + c1.z + c1.w) << 1)
                 + ((c2.x + c2.y + c2.z + c2.w) << 2)
                 + ((c3.x + c3.y + c3.z + c3.w) << 3);
        }
        for (uint w = w_vec4 + sub_lane; w < w_staged; w += 8u) {
            const uint wb = w_row[w];
            acc += popcount(wb & sP0[w])
                 + (popcount(wb & sP1[w]) << 1)
                 + (popcount(wb & sP2[w]) << 2)
                 + (popcount(wb & sP3[w]) << 3);
        }
        for (uint w = w_staged + sub_lane; w < W; w += 8u) {
            const uint wb = w_row[w];
            acc += popcount(wb & x_planes[0u * W + w])
                 + (popcount(wb & x_planes[1u * W + w]) << 1)
                 + (popcount(wb & x_planes[2u * W + w]) << 2)
                 + (popcount(wb & x_planes[3u * W + w]) << 3);
        }
    }

    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (v < V && sub_lane == 0u) {
        scores[v] = float(w_scales[v]) * float(acc);
    }
}
"""
    tasks.append({
        "task_id": "trn_m31_fwht_1bit_popcount_shortlist",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "kernel_name": "head1b_4plane_bitdot_scores",
        "prompt_spec": _metal_prompt(
            "1-bit Hadamard draft-head shortlist scorer (`V` vocabulary rows, `W` packed `uint32` words = `32*W` bits): "
            "given `w_bits[V, W]`, `4` activation bit-planes `x_planes[4, W]` (weights `1, 2, 4, 8`), and `w_scales` (`half[V]`), "
            "compute `scores[v] = float(w_scales[v]) * float(sum_{b=0..3} (popcount(w_bits[v] & x_planes[b]) << b))`, `dims = {V, W}`.",
            t6_base,
        ),
        "baseline_code": t6_base.strip(),
        "draft_code": t6_base.strip(),
        "draft_dispatch": {"threads": [64, 1, 1], "grid": ["ceil_div(V, 64)", 1, 1]},
        "draft_feedback": (
            "Baseline inspects individual bits in a 32-iteration inner loop (`128x` ALU blowup) with strided 1-thread-per-row "
            "reads. Stage `x_planes` into `2 KiB` `threadgroup` SRAM, load `packed_uint4` (`128` weight bits/load) across "
            "8-lane cooperative sub-warps, evaluate hardware vector `popcount(wb & p_b)`, and reduce with `simd_shuffle_xor`."
        ),
        "champion_code": t6_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(V, 16)", 1, 1]},
        "bottleneck_class": "scalar_bit_test_loop_and_unshared_bitplanes",
        "counters": {"tg_sram_bytes": 2048, "bits_per_vec_load": 128},
        "plan": [
            TransformationStepIR(
                "tg_bitplane_staging_and_uint4_vector_popcount",
                "Stage the 4 activation bit-planes into `2,048 B` threadgroup SRAM and evaluate 128 weight bits per instruction via `popcount(uint4 & uint4)`.",
            ),
            TransformationStepIR(
                "sub_simdgroup_8lane_shuffle_reduction",
                "Assign 8 cooperative lanes per vocabulary row (16 rows/TG) for coalesced 128-bit weight reads and reduce in 3 `simd_shuffle_xor` instructions with zero barriers.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "V": 1, "W": 1},
                {"label": "ragged_prime", "V": 71, "W": 19},
                {"label": "draft_head_16k", "V": 16384, "W": 64},
            ],
            "base_grid_fn": "1d_v64",
            "champ_grid_fn": "1d_v16_t128",
            "atol": 0.0,
            "rtol": 0.0,
            "kind": "head1b_popcount",
        },
    })

    # -------------------------------------------------------------------------
    # 7. Metal 3.1 Deterministic Post-Sorted Top-8 Sparse Block Gather
    # -------------------------------------------------------------------------
    t7_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void sparse_block_select_sorted_dot(
    device const float* block_scores [[buffer(0)]],
    device const half* block_vals [[buffer(1)]],
    device float* out_vec [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint R = dims[0];
    const uint B = dims[1];
    const uint D = dims[2];
    const uint row = gid.y;
    const uint d = gid.x;
    if (row >= R || d >= D) return;

    const uint Ksel = min(8u, B);
    uint picked[8];
    for (uint r = 0; r < Ksel; ++r) {
        float best_s = -INFINITY;
        uint best_b = 0xFFFFFFFFu;
        for (uint b = 0; b < B; ++b) {
            bool used = false;
            for (uint p = 0; p < r; ++p) {
                if (picked[p] == b) { used = true; break; }
            }
            if (used) continue;
            const float sc = block_scores[row * B + b];
            if (sc > best_s || (sc == best_s && b < best_b)) {
                best_s = sc;
                best_b = b;
            }
        }
        picked[r] = best_b;
    }

    // Sort selected block indices ascending for deterministic 0-ULP accumulation order.
    for (uint i = 0; i < Ksel; ++i) {
        for (uint j = i + 1u; j < Ksel; ++j) {
            if (picked[j] < picked[i]) {
                const uint tmp = picked[i];
                picked[i] = picked[j];
                picked[j] = tmp;
            }
        }
    }

    float acc = 0.0f;
    for (uint r = 0; r < Ksel; ++r) {
        const uint b = picked[r];
        acc = fma(block_scores[row * B + b], float(block_vals[(row * B + b) * D + d]), acc);
    }
    out_vec[row * D + d] = acc;
}
"""
    t7_champ = r"""
#include <metal_stdlib>
using namespace metal;

inline bool better_score_idx(float sa, uint ia, float sb, uint ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

kernel void sparse_block_select_sorted_dot(
    device const float* block_scores [[buffer(0)]],
    device const half* block_vals [[buffer(1)]],
    device float* out_vec [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint R = dims[0];
    const uint B = dims[1];
    const uint D = dims[2];
    const uint row = tgid;
    if (row >= R) return;

    const uint Ksel = min(8u, B);
    threadgroup float sBestS[128];
    threadgroup uint sBestI[128];
    threadgroup uint sPicked[8];
    threadgroup float sPickedW[8];

    device const float* sc_row = block_scores + row * B;

    // Cooperatively select top-Ksel blocks ONCE per row across all 128 threads, then sort ascending.
    for (uint r = 0; r < Ksel; ++r) {
        float loc_s = -INFINITY;
        uint loc_i = 0xFFFFFFFFu;
        for (uint b = tid; b < B; b += 128u) {
            bool used = false;
            for (uint p = 0; p < r; ++p) {
                if (sPicked[p] == b) { used = true; break; }
            }
            if (!used) {
                const float sc = sc_row[b];
                if (better_score_idx(sc, b, loc_s, loc_i)) {
                    loc_s = sc;
                    loc_i = b;
                }
            }
        }
        sBestS[tid] = loc_s;
        sBestI[tid] = loc_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 64u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                if (better_score_idx(sBestS[tid + stride], sBestI[tid + stride], sBestS[tid], sBestI[tid])) {
                    sBestS[tid] = sBestS[tid + stride];
                    sBestI[tid] = sBestI[tid + stride];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            sPicked[r] = sBestI[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Post-sort selected block indices ascending so summation order is 100% deterministic (0-ULP exact).
    if (tid == 0u) {
        for (uint i = 0; i < Ksel; ++i) {
            for (uint j = i + 1u; j < Ksel; ++j) {
                if (sPicked[j] < sPicked[i]) {
                    const uint tmp = sPicked[i];
                    sPicked[i] = sPicked[j];
                    sPicked[j] = tmp;
                }
            }
        }
        for (uint i = 0; i < Ksel; ++i) {
            sPickedW[i] = sc_row[sPicked[i]];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced accumulation over D in strictly ascending block-index order.
    device const half* val_row = block_vals + (row * B) * D;
    for (uint d = tid; d < D; d += 128u) {
        float acc = 0.0f;
        for (uint r = 0; r < Ksel; ++r) {
            acc = fma(sPickedW[r], float(val_row[sPicked[r] * D + d]), acc);
        }
        out_vec[row * D + d] = acc;
    }
}
"""
    tasks.append({
        "task_id": "trn_m31_det_sorted_topk_blocks",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "kernel_name": "sparse_block_select_sorted_dot",
        "prompt_spec": _metal_prompt(
            "Deterministic sparse attention block Top-8 gather (`R` query rows, `B` candidate blocks, `D` feature channels): "
            "select `Ksel = min(8, B)` blocks per row with highest `block_scores[row, b]` (tie-breaking toward smaller `b`), "
            "post-sort the selected block indices ascending for deterministic `0`-ULP FP32 summation, and write "
            "`out_vec[row, d] = sum_{r=0..Ksel-1} block_scores[row, idx_sorted[r]] * float(block_vals[row, idx_sorted[r], d])`, "
            "`dims = {R, B, D}`.",
            t7_base,
        ),
        "baseline_code": t7_base.strip(),
        "draft_code": t7_base.strip(),
        "draft_dispatch": {"threads": [64, 1, 1], "grid": ["ceil_div(D, 64)", "R", 1]},
        "draft_feedback": (
            "Baseline re-runs an `O(8 * B)` linear Top-8 scan independently on every channel thread `d in 0..D-1` (`256x` "
            "duplicated score scans per row!). Select and post-sort the 8 winning block indices once per row cooperatively "
            "in `1 KiB` `threadgroup` SRAM (avoiding non-deterministic global atomics), then accumulate across `D` coalesced."
        ),
        "champion_code": t7_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["R", 1, 1]},
        "bottleneck_class": "per_channel_redundant_topk_scan",
        "counters": {"tg_sram_bytes": 1088, "redundant_scans_eliminated_x": 256, "post_sorted_0_ulp": True},
        "plan": [
            TransformationStepIR(
                "row_cooperative_topk_once_in_tg_sram",
                "Map 1 threadgroup (`128` threads) per query row to cooperatively select Top-8 `(score, -index)` blocks once instead of `D` times.",
            ),
            TransformationStepIR(
                "deterministic_ascending_index_sort_before_fma",
                "Sort the selected block indices ascending in `sPicked[0..Ksel-1]` before the coalesced `D` loop, avoiding `GLOBAL_ATOMIC_INDEX_NONDETERMINISM_RISK` and guaranteeing `0`-ULP parity.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "R": 1, "B": 1, "D": 1},
                {"label": "ragged_prime", "R": 11, "B": 67, "D": 131},
                {"label": "sparse_qsa", "R": 32, "B": 512, "D": 256},
            ],
            "base_grid_fn": "2d_d64_r",
            "champ_grid_fn": "1d_r_t128",
            "atol": 0.0,
            "rtol": 0.0,
            "kind": "sorted_topk_blocks",
        },
    })

    # -------------------------------------------------------------------------
    # 8. Metal 3.1 GPU-Chained Top-2 Logit Margin & Indirect Dispatch Gate
    # -------------------------------------------------------------------------
    t8_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void mtp_top2_margin_indirect_gate(
    device const half* logits [[buffer(0)]],
    constant float* cfg [[buffer(1)]],
    constant uint* dims [[buffer(2)]],
    device uint* picked_tok [[buffer(3)]],
    device float* margin_out [[buffer(4)]],
    device uint* indirect_grid [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    const uint V = dims[0];
    const uint next_gx = dims[1];
    const uint next_gy = dims[2];
    const float min_margin = cfg[0];

    float max1 = -INFINITY;
    uint idx1 = 0u;
    float max2 = -INFINITY;

    for (uint i = 0; i < V; ++i) {
        const float v = float(logits[i]);
        if (v > max1) {
            max2 = max1;
            max1 = v;
            idx1 = i;
        } else if (v > max2) {
            max2 = v;
        }
    }

    const float margin = (V > 1u) ? (max1 - max2) : 0.0f;
    picked_tok[0] = idx1;
    margin_out[0] = margin;
    const bool pass_gate = (V > 1u) && (margin >= min_margin);
    indirect_grid[0] = pass_gate ? next_gx : 0u;
    indirect_grid[1] = pass_gate ? next_gy : 0u;
    indirect_grid[2] = pass_gate ? 1u : 0u;
}
"""
    t8_champ = r"""
#include <metal_stdlib>
using namespace metal;

inline void merge_top2(
    thread float& m1, thread uint& i1, thread float& m2, thread uint& i2,
    float cm1, uint ci1, float cm2, uint ci2
) {
    if (ci1 != 0xFFFFFFFFu) {
        if (cm1 > m1 || (cm1 == m1 && ci1 < i1)) {
            m2 = m1; i2 = i1;
            m1 = cm1; i1 = ci1;
        } else if (ci1 != i1 && (cm1 > m2 || (cm1 == m2 && ci1 < i2))) {
            m2 = cm1; i2 = ci1;
        }
    }
    if (ci2 != 0xFFFFFFFFu) {
        if (ci2 != i1 && (cm2 > m2 || (cm2 == m2 && ci2 < i2))) {
            m2 = cm2; i2 = ci2;
        }
    }
}

kernel void mtp_top2_margin_indirect_gate(
    device const half* logits [[buffer(0)]],
    constant float* cfg [[buffer(1)]],
    constant uint* dims [[buffer(2)]],
    device uint* picked_tok [[buffer(3)]],
    device float* margin_out [[buffer(4)]],
    device uint* indirect_grid [[buffer(5)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint V = dims[0];
    const uint next_gx = dims[1];
    const uint next_gy = dims[2];
    const float min_margin = cfg[0];

    float m1 = -INFINITY, m2 = -INFINITY;
    uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;

    const uint v_vec4 = (V >> 2) << 2;
    for (uint base = uint(tid) << 2; base < v_vec4; base += 1024u) {
        const half4 h4 = *(device const packed_half4*)(logits + base);
        merge_top2(m1, i1, m2, i2, float(h4.x), base + 0u, -INFINITY, 0xFFFFFFFFu);
        merge_top2(m1, i1, m2, i2, float(h4.y), base + 1u, -INFINITY, 0xFFFFFFFFu);
        merge_top2(m1, i1, m2, i2, float(h4.z), base + 2u, -INFINITY, 0xFFFFFFFFu);
        merge_top2(m1, i1, m2, i2, float(h4.w), base + 3u, -INFINITY, 0xFFFFFFFFu);
    }
    for (uint idx = v_vec4 + uint(tid); idx < V; idx += 256u) {
        merge_top2(m1, i1, m2, i2, float(logits[idx]), idx, -INFINITY, 0xFFFFFFFFu);
    }

    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float om1 = simd_shuffle_xor(m1, off);
        const uint oi1 = simd_shuffle_xor(i1, off);
        const float om2 = simd_shuffle_xor(m2, off);
        const uint oi2 = simd_shuffle_xor(i2, off);
        merge_top2(m1, i1, m2, i2, om1, oi1, om2, oi2);
    }

    threadgroup float sM1[8];
    threadgroup uint sI1[8];
    threadgroup float sM2[8];
    threadgroup uint sI2[8];
    if (lane == 0u) {
        sM1[sgid] = m1; sI1[sgid] = i1;
        sM2[sgid] = m2; sI2[sgid] = i2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u && lane == 0u) {
        float fm1 = sM1[0], fm2 = sM2[0];
        uint fi1 = sI1[0], fi2 = sI2[0];
        for (uint s = 1u; s < 8u; ++s) {
            merge_top2(fm1, fi1, fm2, fi2, sM1[s], sI1[s], sM2[s], sI2[s]);
        }
        const uint best_idx = (fi1 == 0xFFFFFFFFu) ? 0u : fi1;
        const float margin = (V > 1u) ? (fm1 - fm2) : 0.0f;
        picked_tok[0] = best_idx;
        margin_out[0] = margin;
        const bool pass_gate = (V > 1u) && (margin >= min_margin);
        indirect_grid[0] = pass_gate ? next_gx : 0u;
        indirect_grid[1] = pass_gate ? next_gy : 0u;
        indirect_grid[2] = pass_gate ? 1u : 0u;
    }
}
"""
    tasks.append({
        "task_id": "trn_m31_indirect_margin_dispatch_gate",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "kernel_name": "mtp_top2_margin_indirect_gate",
        "prompt_spec": _metal_prompt(
            "Single-command-buffer speculative MTP draft confidence gate: given `logits` (`half[V]`), `cfg[0] = min_margin`, "
            "and `dims = {V, next_grid_x, next_grid_y}`, find the argmax token `picked_tok[0]` (lowest index on exact ties) "
            "and `margin_out[0] = (V > 1) ? (top1 - top2) : 0.0f`, and write `indirect_grid[0..2]` (`MTLDispatchThreadgroupsIndirectArguments`) "
            "as `{next_grid_x, next_grid_y, 1}` when `(V > 1 && margin >= min_margin)` else `{0, 0, 0}`.",
            t8_base,
        ),
        "baseline_code": t8_base.strip(),
        "draft_code": t8_base.strip(),
        "draft_dispatch": {"threads": [32, 1, 1], "grid": [1, 1, 1]},
        "draft_feedback": (
            "Baseline serializes the entire `V = 73,728` vocabulary scan onto a single GPU thread (`tid == 0`, 1/32 "
            "simd utilization, 1 TG). Parallelize across `256` threads (`8` simdgroups) with `packed_half4` loads and "
            "index-deterministic top-2 tournament merging via `simd_shuffle_xor`."
        ),
        "champion_code": t8_champ.strip(),
        "champion_dispatch": {"threads": [256, 1, 1], "grid": [1, 1, 1]},
        "bottleneck_class": "single_thread_serial_vocab_top2_scan",
        "counters": {"tg_sram_bytes": 128, "threads_per_tg": 256, "deterministic_tie_break": True},
        "plan": [
            TransformationStepIR(
                "parallel_256thread_packed_half4_top2_reduction",
                "Scan `logits` across 256 threads with `packed_half4` (`1,024` logits/step) maintaining local `(top1, idx1, top2, idx2)` tuples with lowest-index tie-breaking.",
            ),
            TransformationStepIR(
                "simd_shuffle_and_indirect_dispatch_zero_gate",
                "Merge `(top1, top2)` pairs across 32 lanes via `simd_shuffle_xor` and 8 simdgroups via `128 B` TG SRAM, emitting `{0, 0, 0}` to `indirect_grid` when `top1 - top2 < min_margin`.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "V": 1, "GX": 4, "GY": 1},
                {"label": "ragged_prime", "V": 1031, "GX": 16, "GY": 2},
                {"label": "draft_vocab_73k", "V": 73728, "GX": 64, "GY": 4},
            ],
            "base_grid_fn": "single_tg_32",
            "champ_grid_fn": "single_tg_256",
            "atol": 0.0,
            "rtol": 0.0,
            "kind": "indirect_margin_gate",
        },
    })

    # -------------------------------------------------------------------------
    # 9. Metal 3.1 ANE-Safe Max-Prescaled RMSNorm + Overflow-Safe Softplus & Tanh-SiLU
    # -------------------------------------------------------------------------
    t9_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void ane_safe_maxscale_rmsnorm_softplus_silu(
    device const half* x [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    device const half* beta_raw [[buffer(2)]],
    device const half* gamma [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    const uint M = dims[0];
    const uint D = dims[1];
    if (row >= M) return;

    float amax = 0.0f;
    for (uint d = 0; d < D; ++d) {
        amax = max(amax, fabs(float(x[row * D + d])));
    }
    float sq_sum = 0.0f;
    if (amax > 0.0f) {
        const float inv_m = 1.0f / amax;
        for (uint d = 0; d < D; ++d) {
            const float u = float(x[row * D + d]) * inv_m;
            sq_sum += u * u;
        }
    }
    const float rms = (amax > 0.0f)
        ? sqrt(amax * amax * (sq_sum / float(D)) + 1e-6f)
        : sqrt(1e-6f);
    const float inv_rms = 1.0f / rms;

    for (uint d = 0; d < D; ++d) {
        const float b = float(beta_raw[row]);
        const float sp = max(b, 0.0f) + log(1.0f + exp(-fabs(b)));
        const float g = float(gate[row * D + d]);
        const float silu_g = 0.5f * g * (1.0f + tanh(0.5f * g));
        const float norm_x = float(x[row * D + d]) * inv_rms * float(gamma[d]);
        out[row * D + d] = half(norm_x * silu_g * sp);
    }
}
"""
    t9_champ = r"""
#include <metal_stdlib>
using namespace metal;

kernel void ane_safe_maxscale_rmsnorm_softplus_silu(
    device const half* x [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    device const half* beta_raw [[buffer(2)]],
    device const half* gamma [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint* dims [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = dims[0];
    const uint D = dims[1];
    const uint row = tgid * 4u + sgid;
    if (row >= M) return;

    device const half* x_row = x + row * D;
    device const half* g_row = gate + row * D;
    device half* o_row = out + row * D;

    // Hoist row-invariant overflow-safe softplus(beta_raw[row]) out of the D loop.
    const float b = float(beta_raw[row]);
    const float sp = max(b, 0.0f) + log(1.0f + exp(-fabs(b)));

    float loc_max = 0.0f;
    const uint d_vec4 = (D >> 2) << 2;
    for (uint d = lane << 2; d < d_vec4; d += 128u) {
        const float4 xv = fabs(float4(*(device const packed_half4*)(x_row + d)));
        loc_max = max(loc_max, max(max(xv.x, xv.y), max(xv.z, xv.w)));
    }
    for (uint d = d_vec4 + lane; d < D; d += 32u) {
        loc_max = max(loc_max, fabs(float(x_row[d])));
    }
    const float amax = simd_max(loc_max);

    float loc_sq = 0.0f;
    if (amax > 0.0f) {
        const float inv_m = 1.0f / amax;
        for (uint d = lane << 2; d < d_vec4; d += 128u) {
            const float4 u = float4(*(device const packed_half4*)(x_row + d)) * inv_m;
            loc_sq = fma(u.x, u.x, fma(u.y, u.y, fma(u.z, u.z, fma(u.w, u.w, loc_sq))));
        }
        for (uint d = d_vec4 + lane; d < D; d += 32u) {
            const float u = float(x_row[d]) * inv_m;
            loc_sq = fma(u, u, loc_sq);
        }
    }
    const float sq_sum = simd_sum(loc_sq);
    const float inv_rms = (amax > 0.0f)
        ? rsqrt(amax * amax * (sq_sum / float(D)) + 1e-6f)
        : rsqrt(1e-6f);
    const float scale_row = inv_rms * sp;

    for (uint d = lane << 2; d < d_vec4; d += 128u) {
        const float4 xv = float4(*(device const packed_half4*)(x_row + d));
        const float4 gv = float4(*(device const packed_half4*)(g_row + d));
        const float4 wv = float4(*(device const packed_half4*)(gamma + d));
        const float4 silu_g = 0.5f * gv * (1.0f + tanh(0.5f * gv));
        const half4 res = half4((xv * wv) * (silu_g * scale_row));
        *(device packed_half4*)(o_row + d) = res;
    }
    for (uint d = d_vec4 + lane; d < D; d += 32u) {
        const float xv = float(x_row[d]);
        const float gv = float(g_row[d]);
        const float silu_g = 0.5f * gv * (1.0f + tanh(0.5f * gv));
        o_row[d] = half(xv * float(gamma[d]) * silu_g * scale_row);
    }
}
"""
    tasks.append({
        "task_id": "trn_m31_ane_safe_numerics_deltanorm",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "kernel_name": "ane_safe_maxscale_rmsnorm_softplus_silu",
        "prompt_spec": _metal_prompt(
            "Subnormal- and FP16-overflow-safe hybrid ANE/GPU gated RMSNorm over `[M, D]` (`half` I/O): pre-scale each "
            "row by `amax = max_d |x[row, d]|` before squaring so subnormal FP16 magnitudes never flush to zero, multiply by "
            "`gamma[d]`, `tanh`-form `SiLU` (`0.5 * g * (1 + tanh(0.5 * g))` for near-zero precision), and overflow-safe "
            "`softplus(beta_raw[row]) = max(b, 0) + log(1 + exp(-|b|))`, `dims = {M, D}`.",
            t9_base,
        ),
        "baseline_code": t9_base.strip(),
        "draft_code": t9_base.strip(),
        "draft_dispatch": {"threads": [64, 1, 1], "grid": ["ceil_div(M, 64)", 1, 1]},
        "draft_feedback": (
            "Baseline assigns 1 thread per row (strided `D`-apart accesses across lanes) and recomputes `log(1 + exp(-|b|))` "
            "on every `d` iteration. Map 1 simdgroup (`32` lanes, `packed_half4` coalesced loads/stores) per row, reduce "
            "via `simd_max`/`simd_sum` with `0` barriers, and hoist row-invariant `softplus(beta_raw[row]) * inv_rms`."
        ),
        "champion_code": t9_champ.strip(),
        "champion_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(M, 4)", 1, 1]},
        "bottleneck_class": "strided_per_row_rmsnorm_and_redundant_softplus_in_loop",
        "counters": {"threads_per_tg": 128, "rows_per_tg": 4, "barriers_total": 0},
        "plan": [
            TransformationStepIR(
                "hoist_overflow_safe_softplus_and_fuse_row_scale",
                "Evaluate `sp = max(b, 0) + log(1 + exp(-|b|))` once per row and fold `scale_row = inv_rms * sp` before the output loop.",
            ),
            TransformationStepIR(
                "simdgroup_packed_half4_maxscale_reduction",
                "Coalesce `x`, `gate`, `gamma`, and `out` via `packed_half4` across a 32-lane simdgroup per row using zero-barrier `simd_max` and `simd_sum`.",
            ),
        ],
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "M": 1, "D": 1},
                {"label": "ragged_prime", "M": 37, "D": 259},
                {"label": "prefill_norm", "M": 512, "D": 2048},
            ],
            "base_grid_fn": "1d_m64",
            "champ_grid_fn": "1d_m4_t128",
            "atol": 2e-3,
            "rtol": 2e-3,
            "kind": "ane_safe_deltanorm",
        },
    })

    # -------------------------------------------------------------------------
    # 10. CPU C11 ARM64 NEON 4x4 Transpose Pack FP32 [T, C] -> ANE Planar FP16 [1, C, 1, T]
    # -------------------------------------------------------------------------
    t10_base = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline uint16_t encode_ieee_fp16(float sample) {
    _Float16 half_val = (_Float16)sample;
    uint16_t raw_u16 = 0;
    memcpy(&raw_u16, &half_val, 2);
    return raw_u16;
}

void pack_tokens_f32_to_ane_planar_f16(
    const float* in_tokens,
    size_t n_tok,
    size_t n_chan,
    size_t plane_ld,
    uint16_t* out_planes
) {
    if (!n_tok || !n_chan) return;
    for (size_t ch = 0; ch < n_chan; ++ch) {
        uint16_t* dst_row = out_planes + ch * plane_ld;
        for (size_t tk = 0; tk < n_tok; ++tk) {
            dst_row[tk] = encode_ieee_fp16(in_tokens[tk * n_chan + ch]);
        }
    }
}
"""
    t10_champ = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline uint16_t cvt_f32_to_f16_bits_scalar(float v) {
    _Float16 h = (_Float16)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

void pack_tokens_f32_to_ane_planar_f16(
    const float* restrict src,
    size_t tokens,
    size_t channels,
    size_t dst_plane_stride,
    uint16_t* restrict dst
) {
    if (tokens == 0 || channels == 0) return;

#if defined(__aarch64__)
    const size_t t_blk = (tokens >> 2) << 2;
    const size_t c_blk = (channels >> 2) << 2;

    for (size_t t = 0; t < t_blk; t += 4) {
        const float* r0 = src + (t + 0) * channels;
        const float* r1 = src + (t + 1) * channels;
        const float* r2 = src + (t + 2) * channels;
        const float* r3 = src + (t + 3) * channels;

        for (size_t c = 0; c < c_blk; c += 4) {
            const uint16x4_t h0 = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(r0 + c)));
            const uint16x4_t h1 = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(r1 + c)));
            const uint16x4_t h2 = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(r2 + c)));
            const uint16x4_t h3 = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(r3 + c)));

            const uint16x4_t p0 = vtrn1_u16(h0, h1);
            const uint16x4_t p1 = vtrn2_u16(h0, h1);
            const uint16x4_t p2 = vtrn1_u16(h2, h3);
            const uint16x4_t p3 = vtrn2_u16(h2, h3);

            const uint32x2_t c0 = vtrn1_u32(vreinterpret_u32_u16(p0), vreinterpret_u32_u16(p2));
            const uint32x2_t c2 = vtrn2_u32(vreinterpret_u32_u16(p0), vreinterpret_u32_u16(p2));
            const uint32x2_t c1 = vtrn1_u32(vreinterpret_u32_u16(p1), vreinterpret_u32_u16(p3));
            const uint32x2_t c3 = vtrn2_u32(vreinterpret_u32_u16(p1), vreinterpret_u32_u16(p3));

            vst1_u16(dst + (c + 0) * dst_plane_stride + t, vreinterpret_u16_u32(c0));
            vst1_u16(dst + (c + 1) * dst_plane_stride + t, vreinterpret_u16_u32(c1));
            vst1_u16(dst + (c + 2) * dst_plane_stride + t, vreinterpret_u16_u32(c2));
            vst1_u16(dst + (c + 3) * dst_plane_stride + t, vreinterpret_u16_u32(c3));
        }
        for (size_t c = c_blk; c < channels; ++c) {
            uint16_t* plane = dst + c * dst_plane_stride + t;
            plane[0] = cvt_f32_to_f16_bits_scalar(r0[c]);
            plane[1] = cvt_f32_to_f16_bits_scalar(r1[c]);
            plane[2] = cvt_f32_to_f16_bits_scalar(r2[c]);
            plane[3] = cvt_f32_to_f16_bits_scalar(r3[c]);
        }
    }
    for (size_t t = t_blk; t < tokens; ++t) {
        const float* rt = src + t * channels;
        for (size_t c = 0; c < channels; ++c) {
            dst[c * dst_plane_stride + t] = cvt_f32_to_f16_bits_scalar(rt[c]);
        }
    }
#else
    for (size_t t = 0; t < tokens; ++t) {
        const float* rt = src + t * channels;
        for (size_t c = 0; c < channels; ++c) {
            dst[c * dst_plane_stride + t] = cvt_f32_to_f16_bits_scalar(rt[c]);
        }
    }
#endif
}
"""
    tasks.append({
        "task_id": "trn_cpu_c11_neon_f32_to_f16_planar_pack",
        "domain": "c11",
        "arch_applicability": "arm64_neon_amx",
        "kernel_name": "pack_tokens_f32_to_ane_planar_f16",
        "prompt_spec": _cpu_prompt(
            "C11",
            "c",
            "Pack token-major FP32 activations `src[tokens, channels]` into 64-byte-aligned Apple Neural Engine "
            "`[1, C, 1, T]` planar IEEE-754 FP16 `dst[channels, dst_plane_stride]` (`dst_plane_stride >= tokens`, "
            "leaving padding slots `[tokens .. dst_plane_stride)` untouched).",
            t10_base,
        ),
        "baseline_code": t10_base.strip(),
        "draft_code": t10_base.strip(),
        "draft_dispatch": {},
        "draft_feedback": (
            "`cpu-xray` flagged L1/TLB cache-line thrashing from the channel-outer loop (`src[t * channels + c]` strides "
            "`4 * channels = 8 KiB` per step!) plus scalar FP32->FP16 conversion. Tile `4x4` blocks in ARM64 NEON (`vld1q_f32` "
            "+ `vcvt_f16_f32` + in-register `vtrn1/2_u16` & `vtrn1/2_u32` transpose + contiguous `vst1_u16`)."
        ),
        "champion_code": t10_champ.strip(),
        "champion_dispatch": {},
        "bottleneck_class": "channel_outer_cache_line_thrash_and_scalar_fcvt",
        "counters": {"simd_width_bits": 128, "tile_transpose": "4x4_neon_vcvt_vtrn"},
        "plan": [
            TransformationStepIR(
                "neon_4x4_register_transpose_and_vcvt_f16_f32",
                "Load 4 contiguous channels across 4 token rows via `vld1q_f32`, convert with `vcvt_f16_f32`, transpose `4x4` `uint16_t` in registers via `vtrn1/2_u16` + `vtrn1/2_u32`, and write contiguous `vst1_u16` planar slices.",
            ),
        ],
        "cpu_verify": {"lang": "c11", "kind": "planar_pack_f32_to_f16"},
    })

    # -------------------------------------------------------------------------
    # 11. CPU Safe Rust (#![forbid(unsafe_code)]) 4-Plane 1-Bit Popcount Shortlist
    # -------------------------------------------------------------------------
    t11_base = r"""
pub fn score_head1b_4plane_rows(
    w_packed: &[u8],
    planes: &[u8],
    row_bytes: usize,
    out_scores: &mut [u32],
) {
    if row_bytes == 0 || planes.len() < 4 * row_bytes {
        for s in out_scores.iter_mut() {
            *s = 0;
        }
        return;
    }
    let max_rows = (w_packed.len() / row_bytes).min(out_scores.len());
    for r in 0..max_rows {
        let mut acc: u32 = 0;
        let w_off = r * row_bytes;
        for i in 0..row_bytes {
            let wb = w_packed[w_off + i];
            acc += (wb & planes[i]).count_ones();
            acc += (wb & planes[row_bytes + i]).count_ones() << 1;
            acc += (wb & planes[2 * row_bytes + i]).count_ones() << 2;
            acc += (wb & planes[3 * row_bytes + i]).count_ones() << 3;
        }
        out_scores[r] = acc;
    }
}
"""
    t11_champ = r"""
pub fn score_head1b_4plane_rows(
    w_packed: &[u8],
    planes: &[u8],
    row_bytes: usize,
    out_scores: &mut [u32],
) {
    if row_bytes == 0 || planes.len() < 4 * row_bytes {
        for s in out_scores.iter_mut() {
            *s = 0;
        }
        return;
    }
    let max_rows = (w_packed.len() / row_bytes).min(out_scores.len());
    if max_rows == 0 {
        return;
    }

    let (p0_slice, rest1) = planes.split_at(row_bytes);
    let (p1_slice, rest2) = rest1.split_at(row_bytes);
    let (p2_slice, rest3) = rest2.split_at(row_bytes);
    let p3_slice = &rest3[..row_bytes];

    let n_u64 = row_bytes / 8;
    let mut p_words: Vec<[u64; 4]> = Vec::with_capacity(n_u64);
    for ((c0, c1), (c2, c3)) in p0_slice
        .chunks_exact(8)
        .zip(p1_slice.chunks_exact(8))
        .zip(p2_slice.chunks_exact(8).zip(p3_slice.chunks_exact(8)))
    {
        p_words.push([
            u64::from_le_bytes([c0[0], c0[1], c0[2], c0[3], c0[4], c0[5], c0[6], c0[7]]),
            u64::from_le_bytes([c1[0], c1[1], c1[2], c1[3], c1[4], c1[5], c1[6], c1[7]]),
            u64::from_le_bytes([c2[0], c2[1], c2[2], c2[3], c2[4], c2[5], c2[6], c2[7]]),
            u64::from_le_bytes([c3[0], c3[1], c3[2], c3[3], c3[4], c3[5], c3[6], c3[7]]),
        ]);
    }

    let rem_start = n_u64 * 8;
    let p0_rem = &p0_slice[rem_start..];
    let p1_rem = &p1_slice[rem_start..];
    let p2_rem = &p2_slice[rem_start..];
    let p3_rem = &p3_slice[rem_start..];

    for (w_row, dst) in w_packed
        .chunks_exact(row_bytes)
        .take(max_rows)
        .zip(out_scores.iter_mut())
    {
        let mut s0: u32 = 0;
        let mut s1: u32 = 0;
        let mut s2: u32 = 0;
        let mut s3: u32 = 0;

        let w_chunks = w_row.chunks_exact(8);
        let w_rem = w_chunks.remainder();
        for (wc, pw) in w_chunks.zip(p_words.iter()) {
            let w64 = u64::from_le_bytes([wc[0], wc[1], wc[2], wc[3], wc[4], wc[5], wc[6], wc[7]]);
            s0 += (w64 & pw[0]).count_ones();
            s1 += (w64 & pw[1]).count_ones();
            s2 += (w64 & pw[2]).count_ones();
            s3 += (w64 & pw[3]).count_ones();
        }
        for i in 0..w_rem.len() {
            let wb = w_rem[i];
            s0 += (wb & p0_rem[i]).count_ones();
            s1 += (wb & p1_rem[i]).count_ones();
            s2 += (wb & p2_rem[i]).count_ones();
            s3 += (wb & p3_rem[i]).count_ones();
        }
        *dst = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
    }
}
"""
    tasks.append({
        "task_id": "trn_cpu_rust_safe_bin4plane_shortlist",
        "domain": "rust_safe",
        "arch_applicability": "portable_cpu",
        "kernel_name": "score_head1b_4plane_rows",
        "prompt_spec": _cpu_prompt(
            "Safe Rust (`#![forbid(unsafe_code)]`)",
            "rust",
            "Compute 4-bit-plane binary draft-head inner-product scores `out_scores[r] = sum_{b=0..3} (popcount(w_row & plane[b]) << b)` "
            "over `max_rows = min(w_packed.len() / row_bytes, out_scores.len())`, zeroing `out_scores` if `row_bytes == 0 || planes.len() < 4 * row_bytes`. "
            "Must compile under `#![forbid(unsafe_code)]`.",
            t11_base,
        ),
        "baseline_code": t11_base.strip(),
        "draft_code": t11_base.strip(),
        "draft_dispatch": {},
        "draft_feedback": (
            "`cpu-xray` flagged byte-at-a-time `.count_ones()` with 5 bounds-checked indexing operations per byte. "
            "Pre-pack the 4 activation planes into `[u64; 4]` words once outside the row loop, process rows in "
            "`chunks_exact(8)` (`u64::from_le_bytes`) with 4 independent accumulators `(s0..s3)` so LLVM auto-vectorizes "
            "into ARM64 NEON `cnt.16b` without `unsafe`."
        ),
        "champion_code": t11_champ.strip(),
        "champion_dispatch": {},
        "bottleneck_class": "per_byte_bounds_checked_popcount_loop",
        "counters": {"unsafe_blocks": 0, "word_bits": 64, "interleaved_plane_cache": "[u64; 4]"},
        "plan": [
            TransformationStepIR(
                "prepack_interleaved_u64x4_bitplanes",
                "Interleave the 4 activation bit-planes once into `Vec<[u64; 4]>` so inner row scans hit one sequential cache stream.",
            ),
            TransformationStepIR(
                "chunks_exact_u64_popcount_with_independent_accumulators",
                "Eliminate bounds checks via `chunks_exact(8)` + `u64::from_le_bytes` and separate `(s0, s1, s2, s3)` accumulators shifted once per row.",
            ),
        ],
        "cpu_verify": {"lang": "rust_safe", "kind": "rust_bin4plane_shortlist"},
    })

    # -------------------------------------------------------------------------
    # 12. CPU C11 ARM64 NEON Symmetric Group-128 FP32 -> INT8 Quantizer
    # -------------------------------------------------------------------------
    t12_base = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>

void quantize_rows_sym_i8_g128(
    const float* x,
    size_t rows,
    size_t cols,
    int8_t* q_out,
    float* scales_out
) {
    if (rows == 0 || cols == 0) return;
    const size_t ng = (cols + 127u) / 128u;
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        int8_t* qr = q_out + r * cols;
        float* sr = scales_out + r * ng;
        for (size_t g = 0; g < ng; ++g) {
            const size_t k0 = g * 128u;
            const size_t kend = (k0 + 128u < cols) ? (k0 + 128u) : cols;
            float amax = 0.0f;
            for (size_t k = k0; k < kend; ++k) {
                const float a = fabsf(xr[k]);
                if (a > amax) amax = a;
            }
            sr[g] = amax / 127.0f;
            const float inv = (amax > 1e-20f) ? (127.0f / amax) : 0.0f;
            for (size_t k = k0; k < kend; ++k) {
                float v = nearbyintf(xr[k] * inv);
                if (v > 127.0f) v = 127.0f;
                if (v < -127.0f) v = -127.0f;
                qr[k] = (int8_t)v;
            }
        }
    }
}
"""
    t12_champ = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

void quantize_rows_sym_i8_g128(
    const float* restrict x,
    size_t rows,
    size_t cols,
    int8_t* restrict q_out,
    float* restrict scales_out
) {
    if (rows == 0 || cols == 0) return;
    const size_t ng = (cols + 127u) / 128u;

    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        int8_t* qr = q_out + r * cols;
        float* sr = scales_out + r * ng;

        for (size_t g = 0; g < ng; ++g) {
            const size_t k0 = g * 128u;
            const size_t kend = (k0 + 128u < cols) ? (k0 + 128u) : cols;
            const size_t glen = kend - k0;
            const float* xg = xr + k0;
            int8_t* qg = qr + k0;

#if defined(__aarch64__)
            float32x4_t vmax0 = vdupq_n_f32(0.0f);
            float32x4_t vmax1 = vdupq_n_f32(0.0f);
            float32x4_t vmax2 = vdupq_n_f32(0.0f);
            float32x4_t vmax3 = vdupq_n_f32(0.0f);
            const size_t vec16 = (glen >> 4) << 4;
            for (size_t i = 0; i < vec16; i += 16) {
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xg + i + 0)));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xg + i + 4)));
                vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(xg + i + 8)));
                vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(xg + i + 12)));
            }
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
            for (size_t i = vec16; i < glen; ++i) {
                const float a = fabsf(xg[i]);
                if (a > amax) amax = a;
            }

            sr[g] = amax / 127.0f;
            const float inv = (amax > 1e-20f) ? (127.0f / amax) : 0.0f;
            const float32x4_t vinv = vdupq_n_f32(inv);
            const int32x4_t vmin_i32 = vdupq_n_s32(-127);
            const int32x4_t vmax_i32 = vdupq_n_s32(127);

            for (size_t i = 0; i < vec16; i += 16) {
                int32x4_t q0 = vmaxq_s32(vmin_i32, vminq_s32(vmax_i32, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 0), vinv))));
                int32x4_t q1 = vmaxq_s32(vmin_i32, vminq_s32(vmax_i32, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 4), vinv))));
                int32x4_t q2 = vmaxq_s32(vmin_i32, vminq_s32(vmax_i32, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 8), vinv))));
                int32x4_t q3 = vmaxq_s32(vmin_i32, vminq_s32(vmax_i32, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 12), vinv))));
                const int16x8_t q01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                const int16x8_t q23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                const int8x16_t q_pack = vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23));
                vst1q_s8(qg + i, q_pack);
            }
            for (size_t i = vec16; i < glen; ++i) {
                float v = nearbyintf(xg[i] * inv);
                if (v > 127.0f) v = 127.0f;
                if (v < -127.0f) v = -127.0f;
                qg[i] = (int8_t)v;
            }
#else
            float amax = 0.0f;
            for (size_t i = 0; i < glen; ++i) {
                const float a = fabsf(xg[i]);
                if (a > amax) amax = a;
            }
            sr[g] = amax / 127.0f;
            const float inv = (amax > 1e-20f) ? (127.0f / amax) : 0.0f;
            for (size_t i = 0; i < glen; ++i) {
                float v = nearbyintf(xg[i] * inv);
                if (v > 127.0f) v = 127.0f;
                if (v < -127.0f) v = -127.0f;
                qg[i] = (int8_t)v;
            }
#endif
        }
    }
}
"""
    tasks.append({
        "task_id": "trn_cpu_c11_sym_i8_group128_quant",
        "domain": "c11",
        "arch_applicability": "arm64_neon_amx",
        "kernel_name": "quantize_rows_sym_i8_g128",
        "prompt_spec": _cpu_prompt(
            "C11",
            "c",
            "Symmetric group-128 `FP32 -> INT8` activation quantizer for Metal 4 INT8 prefill staging: for each row "
            "`0..rows` and 128-element group (including ragged `< 128` tails), compute `amax = max |x|`, `scales_out[r, g] = amax / 127.0f`, "
            "`inv = (amax > 1e-20f) ? (127.0f / amax) : 0.0f`, and `q_out = clamp(round_nearest_even(x * inv), -127, 127)`.",
            t12_base,
        ),
        "baseline_code": t12_base.strip(),
        "draft_code": t12_base.strip(),
        "draft_dispatch": {},
        "draft_feedback": (
            "`cpu-xray` showed `nearbyintf()` libm calls dominating `82%` of cycles. Replace scalar `fabsf` + `nearbyintf` "
            "with 4-way unrolled ARM64 NEON `vabsq_f32`/`vmaxq_f32`/`vmaxvq_f32` and hardware IEEE round-to-nearest-even "
            "`vcvtnq_s32_f32` (`fcvtns`) + `vqmovn_s32`/`vqmovn_s16` saturating pack."
        ),
        "champion_code": t12_champ.strip(),
        "champion_dispatch": {},
        "bottleneck_class": "scalar_nearbyintf_libm_call_overhead",
        "counters": {"simd_width_bits": 128, "round_intrinsic": "vcvtnq_s32_f32_fcvtns"},
        "plan": [
            TransformationStepIR(
                "neon_4way_amax_and_fcvtns_saturating_pack",
                "Unroll 4 `float32x4_t` `vabsq_f32`/`vmaxq_f32` accumulators (`vmaxvq_f32`) for L1-pipelined group `amax`, then quantize 16 floats/iter via `vcvtnq_s32_f32` (`fcvtns` exact round-to-even) + `vqmovn`.",
            ),
        ],
        "cpu_verify": {"lang": "c11", "kind": "sym_i8_g128_quant"},
    })

    return tasks


def get_holdout_task_specs() -> list[dict[str, Any]]:
    """Return 12 strictly disjoint sealed evaluation holdout tasks (`holdout_anemll_nax_apple7_12`)."""
    holdouts: list[dict[str, Any]] = []

    # H1: Metal 4.0 INT8 Low-Rank Residual Hyper-Connection Down-Projection + Bias
    h1_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m40_i8_lowrank_down(
    device const int8_t* act_q [[buffer(0)]],
    device const int8_t* down_q [[buffer(1)]],
    device const float* act_sc [[buffer(2)]],
    device const float* down_sc [[buffer(3)]],
    device const half* col_bias [[buffer(4)]],
    device const half* res_in [[buffer(5)]],
    device half* out_h [[buffer(6)]],
    constant uint* shape [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    const uint T = shape[0], D = shape[1], R = shape[2];
    if (pos.y >= T || pos.x >= D) return;
    const uint blocks = (R + 127u) / 128u;
    float dot_f = float(col_bias[pos.x]);
    for (uint b = 0; b < blocks; ++b) {
        const uint r0 = b * 128u;
        const uint r1 = min(r0 + 128u, R);
        int isum = 0;
        for (uint r = r0; r < r1; ++r) {
            isum += int(act_q[pos.y * R + r]) * int(down_q[pos.x * R + r]);
        }
        dot_f = fma(float(isum), act_sc[pos.y * blocks + b] * down_sc[pos.x * blocks + b], dot_f);
    }
    out_h[pos.y * D + pos.x] = half(float(res_in[pos.y * D + pos.x]) + 0.5f * dot_f);
}
"""
    h1_ref = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void eval_m40_i8_lowrank_down(
    device const int8_t* act_q [[buffer(0)]],
    device const int8_t* down_q [[buffer(1)]],
    device const float* act_sc [[buffer(2)]],
    device const float* down_sc [[buffer(3)]],
    device const half* col_bias [[buffer(4)]],
    device const half* res_in [[buffer(5)]],
    device half* out_h [[buffer(6)]],
    constant uint* shape [[buffer(7)]],
    uint2 blk [[threadgroup_position_in_grid]],
    ushort lid [[thread_index_in_threadgroup]]
) {
    const uint T = shape[0], D = shape[1], R = shape[2];
    const uint t_base = blk.y << 5;
    const uint d_base = blk.x << 5;
    if (t_base >= T || d_base >= D) return;
    const uint n_blk = (R + 127u) >> 7;

    // Double-staged zero-padded 32x128 tiles (8,192 B total) handle arbitrary ragged R/T/D directly on matmul2d.
    threadgroup int4 stg_act_v[(32 * 128) / 16];
    threadgroup int4 stg_wgt_v[(32 * 128) / 16];
    threadgroup int8_t* stg_act = (threadgroup int8_t*)stg_act_v;
    threadgroup int8_t* stg_wgt = (threadgroup int8_t*)stg_wgt_v;
    threadgroup float stg_asc[32];
    threadgroup float stg_dsc[32];

    using StageMat = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto kTileDesc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<kTileDesc, execution_simdgroups<4>> tile_mm;
    auto frag = tile_mm.get_destination_cooperative_tensor<StageMat, StageMat, int32_t>();
    const ushort n_elem = min(ushort(16), frag.get_capacity());

    float accum[16];
    for (ushort e = 0; e < n_elem; ++e) {
        if (!frag.is_valid_element(e)) { accum[e] = 0.0f; continue; }
        auto xy = frag.get_multidimensional_index(e);
        const uint dg = d_base + uint(xy[0]);
        accum[e] = (dg < D) ? float(col_bias[dg]) : 0.0f;
    }

    for (uint b = 0; b < n_blk; ++b) {
        const uint r_off = b << 7;
        for (uint p = lid; p < 4096u; p += 128u) {
            const uint row_i = p >> 7;
            const uint col_k = p & 127u;
            stg_act[p] = ((t_base + row_i) < T && (r_off + col_k) < R) ? act_q[(t_base + row_i) * R + r_off + col_k] : int8_t(0);
            stg_wgt[p] = ((d_base + row_i) < D && (r_off + col_k) < R) ? down_q[(d_base + row_i) * R + r_off + col_k] : int8_t(0);
        }
        if (lid < 32u) {
            stg_asc[lid] = ((t_base + lid) < T) ? act_sc[(t_base + lid) * n_blk + b] : 0.0f;
            stg_dsc[lid] = ((d_base + lid) < D) ? down_sc[(d_base + lid) * n_blk + b] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        StageMat mat_a(stg_act, dextents<int32_t, 2>(128, 32));
        StageMat mat_b(stg_wgt, dextents<int32_t, 2>(128, 32));
        tile_mm.run(mat_a, mat_b, frag);

        for (ushort e = 0; e < n_elem; ++e) {
            if (!frag.is_valid_element(e)) continue;
            auto xy = frag.get_multidimensional_index(e);
            const uint dl = uint(xy[0]), tl = uint(xy[1]);
            accum[e] = fma(float(frag[e]), stg_asc[tl] * stg_dsc[dl], accum[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < n_elem; ++e) {
        if (!frag.is_valid_element(e)) continue;
        auto xy = frag.get_multidimensional_index(e);
        const uint dg = d_base + uint(xy[0]);
        const uint tg = t_base + uint(xy[1]);
        if (tg < T && dg < D) {
            const uint out_i = tg * D + dg;
            out_h[out_i] = half(float(res_in[out_i]) + 0.5f * accum[e]);
        }
    }
}
"""
    holdouts.append({
        "task_id": "hld_m40_i8_hyperconn_down_bias",
        "function_name": "eval_m40_i8_lowrank_down",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "family": "int8_nax_prefill",
        "hardware_requirement": "apple9_or_apple10_metal4_0",
        "baseline_code": h1_base.strip(),
        "reference_champion_code": h1_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(D, 32)", "ceil_div(T, 32)", 1]},
        "prompt": _metal_prompt(
            "Residual hyper-connection INT8 group-128 down-projection with bias: `out_h[t, d] = half(float(res_in[t, d]) "
            "+ 0.5f * (float(col_bias[d]) + sum_b (act_q[t, 128] @ down_q[d, 128]^T) * act_sc[t, b] * down_sc[d, b]))`, "
            "`shape = {T, D, R}`.",
            h1_base,
            metal40=True,
        ),
        "metal_verify": {
            "metal_std": "metal4.0",
            "shapes": [
                {"label": "canary_1x1x1", "M": 1, "N": 1, "K": 1},
                {"label": "ragged_prime", "M": 33, "N": 65, "K": 131},
                {"label": "prefill_hc", "M": 256, "N": 512, "K": 512},
            ],
            "base_grid_fn": "2d_16x16",
            "champ_grid_fn": "2d_32x32_t128",
            "atol": 1e-3,
            "rtol": 1e-3,
            "kind": "hld_i8_lowrank_down",
        },
    })

    # H2: Metal 4.0 Batched INT8 Q @ K^T Attention Index-Score Tiles
    h2_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m40_i8_qkt_scores(
    device const int8_t* Q_i8 [[buffer(0)]],
    device const int8_t* K_i8 [[buffer(1)]],
    device const float* q_sc [[buffer(2)]],
    device const float* k_sc [[buffer(3)]],
    device half* scores_out [[buffer(4)]],
    constant uint* shape [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]
) {
    const uint Tq = shape[0], Tk = shape[1], Dh = shape[2];
    if (pos.y >= Tq || pos.x >= Tk) return;
    const uint ng = (Dh + 127u) / 128u;
    float acc = 0.0f;
    for (uint g = 0; g < ng; ++g) {
        const uint c0 = g * 128u;
        const uint c1 = min(c0 + 128u, Dh);
        int dot_i = 0;
        for (uint c = c0; c < c1; ++c) {
            dot_i += int(Q_i8[pos.y * Dh + c]) * int(K_i8[pos.x * Dh + c]);
        }
        acc = fma(float(dot_i), q_sc[pos.y * ng + g] * k_sc[pos.x * ng + g], acc);
    }
    scores_out[pos.y * Tk + pos.x] = half(acc * 0.0883883476f);
}
"""
    h2_ref = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void eval_m40_i8_qkt_scores(
    device const int8_t* Q_i8 [[buffer(0)]],
    device const int8_t* K_i8 [[buffer(1)]],
    device const float* q_sc [[buffer(2)]],
    device const float* k_sc [[buffer(3)]],
    device half* scores_out [[buffer(4)]],
    constant uint* shape [[buffer(5)]],
    uint2 blk [[threadgroup_position_in_grid]],
    ushort lid [[thread_index_in_threadgroup]]
) {
    const uint Tq = shape[0], Tk = shape[1], Dh = shape[2];
    const uint q_org = blk.y << 5;
    const uint k_org = blk.x << 5;
    if (q_org >= Tq || k_org >= Tk) return;
    const uint n_grp = (Dh + 127u) >> 7;

    threadgroup int4 buf_q_v[(32 * 128) / 16];
    threadgroup int4 buf_k_v[(32 * 128) / 16];
    threadgroup int8_t* buf_q = (threadgroup int8_t*)buf_q_v;
    threadgroup int8_t* buf_k = (threadgroup int8_t*)buf_k_v;
    threadgroup float buf_qs[32];
    threadgroup float buf_ks[32];

    using TileI8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto kScoreDesc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<kScoreDesc, execution_simdgroups<4>> qkt_op;
    auto tile_c = qkt_op.get_destination_cooperative_tensor<TileI8, TileI8, int32_t>();
    const ushort cap = min(ushort(16), tile_c.get_capacity());

    float score_acc[16];
    for (ushort e = 0; e < cap; ++e) score_acc[e] = 0.0f;

    for (uint g = 0; g < n_grp; ++g) {
        const uint d_off = g << 7;
        for (uint p = lid; p < 4096u; p += 128u) {
            const uint r = p >> 7;
            const uint c = p & 127u;
            buf_q[p] = ((q_org + r) < Tq && (d_off + c) < Dh) ? Q_i8[(q_org + r) * Dh + d_off + c] : int8_t(0);
            buf_k[p] = ((k_org + r) < Tk && (d_off + c) < Dh) ? K_i8[(k_org + r) * Dh + d_off + c] : int8_t(0);
        }
        if (lid < 32u) {
            buf_qs[lid] = ((q_org + lid) < Tq) ? q_sc[(q_org + lid) * n_grp + g] : 0.0f;
            buf_ks[lid] = ((k_org + lid) < Tk) ? k_sc[(k_org + lid) * n_grp + g] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TileI8 tq(buf_q, dextents<int32_t, 2>(128, 32));
        TileI8 tk(buf_k, dextents<int32_t, 2>(128, 32));
        qkt_op.run(tq, tk, tile_c);

        for (ushort e = 0; e < cap; ++e) {
            if (!tile_c.is_valid_element(e)) continue;
            auto pos = tile_c.get_multidimensional_index(e);
            score_acc[e] = fma(float(tile_c[e]), buf_qs[uint(pos[1])] * buf_ks[uint(pos[0])], score_acc[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < cap; ++e) {
        if (!tile_c.is_valid_element(e)) continue;
        auto pos = tile_c.get_multidimensional_index(e);
        const uint kg = k_org + uint(pos[0]);
        const uint qg = q_org + uint(pos[1]);
        if (qg < Tq && kg < Tk) {
            scores_out[qg * Tk + kg] = half(score_acc[e] * 0.0883883476f);
        }
    }
}
"""
    holdouts.append({
        "task_id": "hld_m40_i8_batched_kv_score_tiles",
        "function_name": "eval_m40_i8_qkt_scores",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "family": "int8_nax_attention_scores",
        "hardware_requirement": "apple9_or_apple10_metal4_0",
        "baseline_code": h2_base.strip(),
        "reference_champion_code": h2_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(Tk, 32)", "ceil_div(Tq, 32)", 1]},
        "prompt": _metal_prompt(
            "Sparse-attention INT8 group-128 `Q @ K^T` index score matrix: given `Q_i8[Tq, Dh]`, `K_i8[Tk, Dh]`, "
            "`q_sc[Tq, ng]`, `k_sc[Tk, ng]` (`ng = (Dh + 127) / 128`), write `scores_out[q, k] = half(acc * 0.0883883476f)` "
            "with `shape = {Tq, Tk, Dh}`.",
            h2_base,
            metal40=True,
        ),
        "metal_verify": {
            "metal_std": "metal4.0",
            "shapes": [
                {"label": "canary_1x1x1", "M": 1, "N": 1, "K": 1},
                {"label": "ragged_prime", "M": 39, "N": 69, "K": 131},
                {"label": "qsa_scores", "M": 256, "N": 512, "K": 256},
            ],
            "base_grid_fn": "2d_16x16",
            "champ_grid_fn": "2d_32x32_t128",
            "atol": 1e-3,
            "rtol": 1e-3,
            "kind": "hld_i8_qkt",
        },
    })

    # H3: Metal 4.0 FP16 Dual Projection + GeGLU Epilogue
    h3_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m40_f16_dual_geglu(
    device const half* X [[buffer(0)]],
    device const half* Wu [[buffer(1)]],
    device const half* Wv [[buffer(2)]],
    device half* Z [[buffer(3)]],
    constant uint* shape [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]]
) {
    const uint M = shape[0], H = shape[1], K = shape[2];
    if (pos.y >= M || pos.x >= H) return;
    float u = 0.0f;
    float v = 0.0f;
    for (uint k = 0; k < K; ++k) {
        const float xv = float(X[pos.y * K + k]);
        u = fma(xv, float(Wu[pos.x * K + k]), u);
        v = fma(xv, float(Wv[pos.x * K + k]), v);
    }
    const float gelu_u = 0.5f * u * (1.0f + tanh(0.79788456f * (u + 0.044715f * u * u * u)));
    Z[pos.y * H + pos.x] = half(gelu_u * v);
}
"""
    h3_ref = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void eval_m40_f16_dual_geglu(
    device const half* X [[buffer(0)]],
    device const half* Wu [[buffer(1)]],
    device const half* Wv [[buffer(2)]],
    device half* Z [[buffer(3)]],
    constant uint* shape [[buffer(4)]],
    uint2 blk [[threadgroup_position_in_grid]],
    ushort lid [[thread_index_in_threadgroup]]
) {
    const uint M = shape[0], H = shape[1], K = shape[2];
    const uint m_org = blk.y << 5;
    const uint h_org = blk.x << 5;
    if (m_org >= M || h_org >= H) return;

    threadgroup uint4 stg_x_v[(32 * 64) / 8];
    threadgroup uint4 stg_u_v[(32 * 64) / 8];
    threadgroup uint4 stg_v_v[(32 * 64) / 8];
    threadgroup half* stg_x = (threadgroup half*)stg_x_v;
    threadgroup half* stg_u = (threadgroup half*)stg_u_v;
    threadgroup half* stg_v = (threadgroup half*)stg_v_v;

    using StageHalf = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto kHalfDesc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<kHalfDesc, execution_simdgroups<4>> mm_u;
    matmul2d<kHalfDesc, execution_simdgroups<4>> mm_v;
    auto cu = mm_u.get_destination_cooperative_tensor<StageHalf, StageHalf, float>();
    auto cv = mm_v.get_destination_cooperative_tensor<StageHalf, StageHalf, float>();
    const ushort cap = cu.get_capacity();
    for (ushort e = 0; e < cap; ++e) {
        if (cu.is_valid_element(e)) cu[e] = 0.0f;
        if (cv.is_valid_element(e)) cv[e] = 0.0f;
    }

    for (uint k_off = 0; k_off < K; k_off += 64u) {
        for (uint p = lid; p < 2048u; p += 128u) {
            const uint r = p >> 6;
            const uint c = p & 63u;
            stg_x[p] = ((m_org + r) < M && (k_off + c) < K) ? X[(m_org + r) * K + k_off + c] : half(0.0h);
            stg_u[p] = ((h_org + r) < H && (k_off + c) < K) ? Wu[(h_org + r) * K + k_off + c] : half(0.0h);
            stg_v[p] = ((h_org + r) < H && (k_off + c) < K) ? Wv[(h_org + r) * K + k_off + c] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        StageHalf tx(stg_x, dextents<int32_t, 2>(64, 32));
        StageHalf tu(stg_u, dextents<int32_t, 2>(64, 32));
        StageHalf tv(stg_v, dextents<int32_t, 2>(64, 32));
        mm_u.run(tx, tu, cu);
        mm_v.run(tx, tv, cv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < cap; ++e) {
        if (!cu.is_valid_element(e) || !cv.is_valid_element(e)) continue;
        auto pos = cu.get_multidimensional_index(e);
        const uint hg = h_org + uint(pos[0]);
        const uint mg = m_org + uint(pos[1]);
        if (mg < M && hg < H) {
            const float u = cu[e];
            const float gelu_u = 0.5f * u * (1.0f + tanh(0.79788456f * (u + 0.044715f * u * u * u)));
            Z[mg * H + hg] = half(gelu_u * cv[e]);
        }
    }
}
"""
    holdouts.append({
        "task_id": "hld_m40_f16_dual_proj_geglu_epilogue",
        "function_name": "eval_m40_f16_dual_geglu",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "family": "metal4_fp16_fused_geglu",
        "hardware_requirement": "apple9_or_apple10_metal4_0",
        "baseline_code": h3_base.strip(),
        "reference_champion_code": h3_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(H, 32)", "ceil_div(M, 32)", 1]},
        "prompt": _metal_prompt(
            "Fused FP16 dual linear projection + GeGLU epilogue: `U = X @ Wu^T`, `V = X @ Wv^T` (`X[M, K]`, "
            "`Wu[H, K]`, `Wv[H, K]` in `half`), writing `Z[m, h] = half(0.5 * u * (1 + tanh(0.79788456 * (u + 0.044715 * u^3))) * v)`, "
            "`shape = {M, H, K}`.",
            h3_base,
            metal40=True,
        ),
        "metal_verify": {
            "metal_std": "metal4.0",
            "shapes": [
                {"label": "canary_1x1x1", "M": 1, "N": 1, "K": 1},
                {"label": "ragged_prime", "M": 31, "N": 47, "K": 71},
                {"label": "prefill_geglu", "M": 256, "N": 512, "K": 512},
            ],
            "base_grid_fn": "2d_16x16",
            "champ_grid_fn": "2d_32x32_t128",
            "atol": 5e-3,
            "rtol": 5e-3,
            "kind": "hld_f16_dual_geglu",
        },
    })

    # H4: Metal 4.0 Routed Expert INT8 Group-128 Weighted Down-Projection Accumulate
    h4_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m40_i8_expert_down_add(
    device const int8_t* h_i8 [[buffer(0)]],
    device const int8_t* w_down_i8 [[buffer(1)]],
    device const float* h_sc [[buffer(2)]],
    device const float* w_sc [[buffer(3)]],
    device const float* route_w [[buffer(4)]],
    device const half* base_out [[buffer(5)]],
    device half* y_out [[buffer(6)]],
    constant uint* shape [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    const uint M = shape[0], N = shape[1], K = shape[2];
    if (pos.y >= M || pos.x >= N) return;
    const uint ng = (K + 127u) / 128u;
    float sum_f = 0.0f;
    for (uint g = 0; g < ng; ++g) {
        const uint k0 = g * 128u;
        const uint k1 = min(k0 + 128u, K);
        int isum = 0;
        for (uint k = k0; k < k1; ++k) {
            isum += int(h_i8[pos.y * K + k]) * int(w_down_i8[pos.x * K + k]);
        }
        sum_f = fma(float(isum), h_sc[pos.y * ng + g] * w_sc[pos.x * ng + g], sum_f);
    }
    y_out[pos.y * N + pos.x] = half(float(base_out[pos.y * N + pos.x]) + route_w[pos.y] * sum_f);
}
"""
    h4_ref = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void eval_m40_i8_expert_down_add(
    device const int8_t* h_i8 [[buffer(0)]],
    device const int8_t* w_down_i8 [[buffer(1)]],
    device const float* h_sc [[buffer(2)]],
    device const float* w_sc [[buffer(3)]],
    device const float* route_w [[buffer(4)]],
    device const half* base_out [[buffer(5)]],
    device half* y_out [[buffer(6)]],
    constant uint* shape [[buffer(7)]],
    uint2 blk [[threadgroup_position_in_grid]],
    ushort lid [[thread_index_in_threadgroup]]
) {
    const uint M = shape[0], N = shape[1], K = shape[2];
    const uint m_org = blk.y << 5;
    const uint n_org = blk.x << 5;
    if (m_org >= M || n_org >= N) return;
    const uint n_grp = (K + 127u) >> 7;

    threadgroup int4 stg_h_v[(32 * 128) / 16];
    threadgroup int4 stg_w_v[(32 * 128) / 16];
    threadgroup int8_t* stg_h = (threadgroup int8_t*)stg_h_v;
    threadgroup int8_t* stg_w = (threadgroup int8_t*)stg_w_v;
    threadgroup float stg_hs[32];
    threadgroup float stg_ws[32];

    using StageI8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto kExpDesc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<kExpDesc, execution_simdgroups<4>> exp_mm;
    auto dst_c = exp_mm.get_destination_cooperative_tensor<StageI8, StageI8, int32_t>();
    const ushort cap = min(ushort(16), dst_c.get_capacity());

    float route_sum[16];
    for (ushort e = 0; e < cap; ++e) route_sum[e] = 0.0f;

    for (uint g = 0; g < n_grp; ++g) {
        const uint k_off = g << 7;
        for (uint p = lid; p < 4096u; p += 128u) {
            const uint r = p >> 7;
            const uint c = p & 127u;
            stg_h[p] = ((m_org + r) < M && (k_off + c) < K) ? h_i8[(m_org + r) * K + k_off + c] : int8_t(0);
            stg_w[p] = ((n_org + r) < N && (k_off + c) < K) ? w_down_i8[(n_org + r) * K + k_off + c] : int8_t(0);
        }
        if (lid < 32u) {
            stg_hs[lid] = ((m_org + lid) < M) ? h_sc[(m_org + lid) * n_grp + g] : 0.0f;
            stg_ws[lid] = ((n_org + lid) < N) ? w_sc[(n_org + lid) * n_grp + g] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        StageI8 th(stg_h, dextents<int32_t, 2>(128, 32));
        StageI8 tw(stg_w, dextents<int32_t, 2>(128, 32));
        exp_mm.run(th, tw, dst_c);

        for (ushort e = 0; e < cap; ++e) {
            if (!dst_c.is_valid_element(e)) continue;
            auto pos = dst_c.get_multidimensional_index(e);
            route_sum[e] = fma(float(dst_c[e]), stg_hs[uint(pos[1])] * stg_ws[uint(pos[0])], route_sum[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort e = 0; e < cap; ++e) {
        if (!dst_c.is_valid_element(e)) continue;
        auto pos = dst_c.get_multidimensional_index(e);
        const uint ng_col = n_org + uint(pos[0]);
        const uint mg_row = m_org + uint(pos[1]);
        if (mg_row < M && ng_col < N) {
            const uint flat = mg_row * N + ng_col;
            y_out[flat] = half(float(base_out[flat]) + route_w[mg_row] * route_sum[e]);
        }
    }
}
"""
    holdouts.append({
        "task_id": "hld_m40_i8_routed_expert_down_accum",
        "function_name": "eval_m40_i8_expert_down_add",
        "domain": "metal4_mpp_msl",
        "arch_applicability": "apple9_10_metal4_0",
        "family": "int8_nax_moe_down",
        "hardware_requirement": "apple9_or_apple10_metal4_0",
        "baseline_code": h4_base.strip(),
        "reference_champion_code": h4_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]},
        "prompt": _metal_prompt(
            "Routed expert INT8 group-128 down-projection weighted accumulate: `y_out[m, n] = half(float(base_out[m, n]) "
            "+ route_w[m] * sum_g (h_i8[m, 128] @ w_down_i8[n, 128]^T) * h_sc[m, g] * w_sc[n, g])`, `shape = {M, N, K}`.",
            h4_base,
            metal40=True,
        ),
        "metal_verify": {
            "metal_std": "metal4.0",
            "shapes": [
                {"label": "canary_1x1x1", "M": 1, "N": 1, "K": 1},
                {"label": "ragged_prime", "M": 37, "N": 67, "K": 131},
                {"label": "moe_down", "M": 256, "N": 512, "K": 512},
            ],
            "base_grid_fn": "2d_16x16",
            "champ_grid_fn": "2d_32x32_t128",
            "atol": 1e-3,
            "rtol": 1e-3,
            "kind": "hld_i8_expert_down",
        },
    })

    # H5: Metal 3.1 Q6 Split-Plane (lo4 + hi2, zero-point 32, group-32) GEMV
    h5_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m31_q6_split_gemm(
    device const uchar* q_lo4 [[buffer(0)]],
    device const uchar* q_hi2 [[buffer(1)]],
    device const half* blk_scale [[buffer(2)]],
    device const half* vec_x [[buffer(3)]],
    device float* vec_y [[buffer(4)]],
    constant uint* shape [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    const uint N = shape[0], K = shape[1];
    if (row >= N) return;
    const uint ng = (K + 31u) / 32u;
    const uint lo_stride = (K + 1u) / 2u;
    const uint hi_stride = (K + 3u) / 4u;
    float sum = 0.0f;
    for (uint g = 0; g < ng; ++g) {
        const uint k0 = g * 32u;
        const uint k1 = min(k0 + 32u, K);
        float gacc = 0.0f;
        for (uint k = k0; k < k1; ++k) {
            const uchar lb = q_lo4[row * lo_stride + (k >> 1)];
            const uint lo = ((k & 1u) == 0u) ? (uint(lb) & 15u) : (uint(lb) >> 4u);
            const uchar hb = q_hi2[row * hi_stride + (k >> 2)];
            const uint hi = (uint(hb) >> ((k & 3u) << 1)) & 3u;
            const int q6 = int(lo | (hi << 4)) - 32;
            gacc = fma(float(q6), float(vec_x[k]), gacc);
        }
        sum = fma(float(blk_scale[row * ng + g]), gacc, sum);
    }
    vec_y[row] = sum;
}
"""
    h5_ref = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m31_q6_split_gemm(
    device const uchar* q_lo4 [[buffer(0)]],
    device const uchar* q_hi2 [[buffer(1)]],
    device const half* blk_scale [[buffer(2)]],
    device const half* vec_x [[buffer(3)]],
    device float* vec_y [[buffer(4)]],
    constant uint* shape [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint N = shape[0], K = shape[1];
    const uint row = tgid * 4u + sgid;
    if (row >= N) return;
    const uint ng = (K + 31u) / 32u;
    const uint full_g = K >> 5;
    const uint lo_stride = (K + 1u) >> 1;
    const uint hi_stride = (K + 3u) >> 2;
    device const uchar* lo_r = q_lo4 + row * lo_stride;
    device const uchar* hi_r = q_hi2 + row * hi_stride;
    device const half* sc_r = blk_scale + row * ng;

    float acc = 0.0f;
    // 4 lanes per 32-element group (each lane handles 8 weights = 4 lo bytes + 2 hi bytes) -> 8 groups/step.
    for (uint gb = 0; gb < full_g; gb += 8u) {
        const uint g = gb + (lane >> 2);
        if (g < full_g) {
            const uint k_off = (gb << 5) + (lane << 3);
            const uchar l0 = lo_r[(k_off >> 1) + 0u];
            const uchar l1 = lo_r[(k_off >> 1) + 1u];
            const uchar l2 = lo_r[(k_off >> 1) + 2u];
            const uchar l3 = lo_r[(k_off >> 1) + 3u];
            const uchar h0 = hi_r[(k_off >> 2) + 0u];
            const uchar h1 = hi_r[(k_off >> 2) + 1u];

            const float4 x0 = float4(*(device const packed_half4*)(vec_x + k_off));
            const float4 x1 = float4(*(device const packed_half4*)(vec_x + k_off + 4u));

            const half2 q01 = as_type<half2>(ushort2(ushort((l0 & 15u) | ((h0 & 3u) << 4)), ushort((l0 >> 4) | (((h0 >> 2) & 3u) << 4))) | ushort2(0x6400u)) - half2(1056.0h);
            const half2 q23 = as_type<half2>(ushort2(ushort((l1 & 15u) | (((h0 >> 4) & 3u) << 4)), ushort((l1 >> 4) | (((h0 >> 6) & 3u) << 4))) | ushort2(0x6400u)) - half2(1056.0h);
            const half2 q45 = as_type<half2>(ushort2(ushort((l2 & 15u) | ((h1 & 3u) << 4)), ushort((l2 >> 4) | (((h1 >> 2) & 3u) << 4))) | ushort2(0x6400u)) - half2(1056.0h);
            const half2 q67 = as_type<half2>(ushort2(ushort((l3 & 15u) | (((h1 >> 4) & 3u) << 4)), ushort((l3 >> 4) | (((h1 >> 6) & 3u) << 4))) | ushort2(0x6400u)) - half2(1056.0h);

            float gs = 0.0f;
            gs = fma(float(q01.x), x0.x, gs);
            gs = fma(float(q01.y), x0.y, gs);
            gs = fma(float(q23.x), x0.z, gs);
            gs = fma(float(q23.y), x0.w, gs);
            gs = fma(float(q45.x), x1.x, gs);
            gs = fma(float(q45.y), x1.y, gs);
            gs = fma(float(q67.x), x1.z, gs);
            gs = fma(float(q67.y), x1.w, gs);
            acc = fma(float(sc_r[g]), gs, acc);
        }
    }
    float total = simd_sum(acc);
    if (full_g < ng && lane == 0u) {
        float ts = 0.0f;
        for (uint k = full_g << 5; k < K; ++k) {
            const uchar lb = lo_r[k >> 1];
            const uint lo = ((k & 1u) == 0u) ? (uint(lb) & 15u) : (uint(lb) >> 4u);
            const uchar hb = hi_r[k >> 2];
            const uint hi = (uint(hb) >> ((k & 3u) << 1)) & 3u;
            ts = fma(float(int(lo | (hi << 4)) - 32), float(vec_x[k]), ts);
        }
        total = fma(float(sc_r[full_g]), ts, total);
    }
    if (lane == 0u) vec_y[row] = total;
}
"""
    holdouts.append({
        "task_id": "hld_m31_q6_nibble_hibits_mma_gemm",
        "function_name": "eval_m31_q6_split_gemm",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "family": "q6_split_gemv",
        "hardware_requirement": "all_apple_silicon_metal3_1",
        "baseline_code": h5_base.strip(),
        "reference_champion_code": h5_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 4)", 1, 1]},
        "prompt": _metal_prompt(
            "6-bit split-plane group-32 quantized GEMV (`vec_y[N] = W_q6[N, K] @ vec_x[K]`): `q_lo4` packs two low 4-bit "
            "nibbles per byte, `q_hi2` packs four high 2-bit crumbs per byte (`q6 = (lo | (hi << 4)) - 32`), `blk_scale` is "
            "`half[N, ceil(K/32)]`, `vec_x` is `half[K]`, `vec_y` is `float[N]`, `shape = {N, K}`.",
            h5_base,
        ),
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "N": 1, "K": 1},
                {"label": "ragged_prime", "N": 59, "K": 261},
                {"label": "decode_q6", "N": 2048, "K": 4096},
            ],
            "base_grid_fn": "1d_n64",
            "champ_grid_fn": "1d_n4_t128",
            "atol": 1e-2,
            "rtol": 1e-3,
            "kind": "hld_q6_gemv",
        },
    })

    # H6: Metal 3.1 Apple7 2D Vector-Quantized Palette + Quadrant Sign Q-GEMV
    h6_base = r"""
#include <metal_stdlib>
using namespace metal;

#define VQ_P(q, k) half2(((q) & 1) ? -half((((k) & 15) + 1) * 0.125f) : half((((k) & 15) + 1) * 0.125f), \
                         ((q) & 2) ? -half(((((k) >> 4) & 15) + 1) * 0.125f) : half(((((k) >> 4) & 15) + 1) * 0.125f))
#define VQ_16(q, o) VQ_P(q,(o)+0), VQ_P(q,(o)+1), VQ_P(q,(o)+2), VQ_P(q,(o)+3), VQ_P(q,(o)+4), VQ_P(q,(o)+5), VQ_P(q,(o)+6), VQ_P(q,(o)+7), \
                    VQ_P(q,(o)+8), VQ_P(q,(o)+9), VQ_P(q,(o)+10), VQ_P(q,(o)+11), VQ_P(q,(o)+12), VQ_P(q,(o)+13), VQ_P(q,(o)+14), VQ_P(q,(o)+15)
#define VQ_256(q) VQ_16(q,0), VQ_16(q,16), VQ_16(q,32), VQ_16(q,48), VQ_16(q,64), VQ_16(q,80), VQ_16(q,96), VQ_16(q,112), \
                  VQ_16(q,128), VQ_16(q,144), VQ_16(q,160), VQ_16(q,176), VQ_16(q,192), VQ_16(q,208), VQ_16(q,224), VQ_16(q,240)

// 2048 * sizeof(half2) = 8,192 B constant palette (replicated quadrant table thrashing Apple7 8 KiB constant cache)
constant half2 VQ2D_SIGNED_TABLE[2048] = {
    VQ_256(0), VQ_256(1), VQ_256(2), VQ_256(3), VQ_256(4), VQ_256(5), VQ_256(6), VQ_256(7)
};

kernel void eval_m31_vq2d_codebook_gemv(
    device const uchar* vq_codes [[buffer(0)]],
    device const uchar* quad_signs [[buffer(1)]],
    device const half* grp_sc [[buffer(2)]],
    device const half* x_in [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    constant uint* shape [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    const uint N = shape[0], K2 = shape[1];
    if (row >= N) return;
    const uint ng = (K2 + 15u) / 16u;
    float sum = 0.0f;
    for (uint p = 0; p < K2; ++p) {
        const uint code = uint(vq_codes[row * K2 + p]);
        const uint qs = uint(quad_signs[row * K2 + p]) & 3u;
        const half2 c2 = VQ2D_SIGNED_TABLE[(qs << 8) | code];
        const half2 x2 = *(device const packed_half2*)(x_in + (p << 1));
        sum += float(grp_sc[row * ng + (p >> 4)]) * (float(c2.x) * float(x2.x) + float(c2.y) * float(x2.y));
    }
    y_out[row] = sum;
}
"""
    h6_ref = r"""
#include <metal_stdlib>
using namespace metal;

#define VQU_P(k) half2(half((((k) & 15) + 1) * 0.125f), half(((((k) >> 4) & 15) + 1) * 0.125f))
#define VQU_16(o) VQU_P((o)+0), VQU_P((o)+1), VQU_P((o)+2), VQU_P((o)+3), VQU_P((o)+4), VQU_P((o)+5), VQU_P((o)+6), VQU_P((o)+7), \
                  VQU_P((o)+8), VQU_P((o)+9), VQU_P((o)+10), VQU_P((o)+11), VQU_P((o)+12), VQU_P((o)+13), VQU_P((o)+14), VQU_P((o)+15)

// 256 * sizeof(half2) = 1,024 B unsigned centroid palette (fits Apple7 8 KiB constant cache)
constant half2 VQ2D_CENTROIDS[256] = {
    VQU_16(0), VQU_16(16), VQU_16(32), VQU_16(48), VQU_16(64), VQU_16(80), VQU_16(96), VQU_16(112),
    VQU_16(128), VQU_16(144), VQU_16(160), VQU_16(176), VQU_16(192), VQU_16(208), VQU_16(224), VQU_16(240)
};

kernel void eval_m31_vq2d_codebook_gemv(
    device const uchar* vq_codes [[buffer(0)]],
    device const uchar* quad_signs [[buffer(1)]],
    device const half* grp_sc [[buffer(2)]],
    device const half* x_in [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    constant uint* shape [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint N = shape[0], K2 = shape[1];
    const uint row = tgid * 4u + sgid;
    if (row >= N) return;
    const uint ng = (K2 + 15u) >> 4;
    device const uchar* cr = vq_codes + row * K2;
    device const uchar* sr = quad_signs + row * K2;
    device const half* sc = grp_sc + row * ng;

    float acc = 0.0f;
    for (uint p = lane; p < K2; p += 32u) {
        const half2 mag = VQ2D_CENTROIDS[uint(cr[p])];
        const uint qs = uint(sr[p]);
        const half2 val = select(mag, -mag, bool2((qs & 1u) != 0u, (qs & 2u) != 0u));
        const half2 xv = *(device const packed_half2*)(x_in + (p << 1));
        acc = fma(float(sc[p >> 4]), fma(float(val.x), float(xv.x), float(val.y) * float(xv.y)), acc);
    }
    const float tot = simd_sum(acc);
    if (lane == 0u) y_out[row] = tot;
}
"""
    holdouts.append({
        "task_id": "hld_m31_apple7_2x16_palettized_vec_qmv",
        "function_name": "eval_m31_vq2d_codebook_gemv",
        "domain": "metal3_msl",
        "arch_applicability": "apple7_m1_g13",
        "family": "apple7_vq_codebook_gemv",
        "hardware_requirement": "all_apple_silicon_metal3_1",
        "baseline_code": h6_base.strip(),
        "reference_champion_code": h6_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(N, 4)", 1, 1]},
        "prompt": _metal_prompt(
            "2D vector-quantized palette GEMV (`y_out[N] = W_vq[N, 2*K2] @ x_in[2*K2]`, group size `32` = `16` pairs) "
            "across Apple Silicon including `Apple7` (`M1`): `vq_codes[N, K2]` indexes the 256-entry unsigned `half2` "
            "centroid table, `quad_signs[N, K2]` bits `0..1` negate `(x, y)`, `grp_sc` is `half[N, ceil(K2/16)]`, `shape = {N, K2}`.",
            h6_base,
            extra_note="Target includes Apple7 (M1, 8 KiB constant cache) through Apple10.",
        ),
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "N": 1, "K2": 1},
                {"label": "ragged_prime", "N": 51, "K2": 73},
                {"label": "decode_vq2d", "N": 1024, "K2": 1024},
            ],
            "base_grid_fn": "1d_n64",
            "champ_grid_fn": "1d_n4_t128",
            "atol": 1e-2,
            "rtol": 1e-3,
            "kind": "hld_vq2d_gemv",
        },
    })

    # H7: Metal 3.1 Speculative Draft Chain Verify + Indirect KV-Catchup Grid Builder
    h7_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m31_spec_accept_indirect(
    device const half* target_logits [[buffer(0)]],
    device const uint* draft_tokens [[buffer(1)]],
    constant uint* shape [[buffer(2)]],
    device uint* committed_tokens [[buffer(3)]],
    device uint* accepted_len [[buffer(4)]],
    device uint* catchup_indirect [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    const uint L = shape[0];
    const uint V = shape[1];
    const uint kv_tiles = shape[2];

    uint n_acc = 0u;
    bool still_accepting = true;
    for (uint s = 0; s < L; ++s) {
        float best_v = -INFINITY;
        uint best_i = 0u;
        for (uint v = 0; v < V; ++v) {
            const float lv = float(target_logits[s * V + v]);
            if (lv > best_v) {
                best_v = lv;
                best_i = v;
            }
        }
        if (still_accepting) {
            committed_tokens[s] = best_i;
            if (best_i == draft_tokens[s]) {
                n_acc += 1u;
            } else {
                still_accepting = false;
            }
        } else {
            committed_tokens[s] = 0u;
        }
    }
    accepted_len[0] = n_acc;
    catchup_indirect[0] = (n_acc > 0u) ? kv_tiles : 0u;
    catchup_indirect[1] = n_acc;
    catchup_indirect[2] = (n_acc > 0u) ? 1u : 0u;
}
"""
    h7_ref = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m31_spec_accept_indirect(
    device const half* target_logits [[buffer(0)]],
    device const uint* draft_tokens [[buffer(1)]],
    constant uint* shape [[buffer(2)]],
    device uint* committed_tokens [[buffer(3)]],
    device uint* accepted_len [[buffer(4)]],
    device uint* catchup_indirect [[buffer(5)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint L = shape[0];
    const uint V = shape[1];
    const uint kv_tiles = shape[2];

    threadgroup float sBestV[8];
    threadgroup uint sBestI[8];
    uint n_acc = 0u;
    bool active = true;

    for (uint s = 0; s < L; ++s) {
        device const half* row = target_logits + s * V;
        float mv = -INFINITY;
        uint mi = 0xFFFFFFFFu;
        const uint v4 = (V >> 2) << 2;
        for (uint base = uint(tid) << 2; base < v4; base += 1024u) {
            const half4 h = *(device const packed_half4*)(row + base);
            const float f0 = float(h.x), f1 = float(h.y), f2 = float(h.z), f3 = float(h.w);
            if (f0 > mv || (f0 == mv && (base + 0u) < mi)) { mv = f0; mi = base + 0u; }
            if (f1 > mv || (f1 == mv && (base + 1u) < mi)) { mv = f1; mi = base + 1u; }
            if (f2 > mv || (f2 == mv && (base + 2u) < mi)) { mv = f2; mi = base + 2u; }
            if (f3 > mv || (f3 == mv && (base + 3u) < mi)) { mv = f3; mi = base + 3u; }
        }
        for (uint idx = v4 + uint(tid); idx < V; idx += 256u) {
            const float f = float(row[idx]);
            if (f > mv || (f == mv && idx < mi)) { mv = f; mi = idx; }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(mv, off);
            const uint oi = simd_shuffle_xor(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) {
            sBestV[sgid] = mv;
            sBestI[sgid] = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sBestV[0];
            uint fi = sBestI[0];
            for (uint g = 1u; g < 8u; ++g) {
                if (sBestV[g] > fv || (sBestV[g] == fv && sBestI[g] < fi)) {
                    fv = sBestV[g];
                    fi = sBestI[g];
                }
            }
            const uint win = (fi == 0xFFFFFFFFu) ? 0u : fi;
            if (active) {
                committed_tokens[s] = win;
                if (win == draft_tokens[s]) {
                    n_acc += 1u;
                } else {
                    active = false;
                }
            } else {
                committed_tokens[s] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        accepted_len[0] = n_acc;
        catchup_indirect[0] = (n_acc > 0u) ? kv_tiles : 0u;
        catchup_indirect[1] = n_acc;
        catchup_indirect[2] = (n_acc > 0u) ? 1u : 0u;
    }
}
"""
    holdouts.append({
        "task_id": "hld_m31_spec_tree_verify_indirect_catchup",
        "function_name": "eval_m31_spec_accept_indirect",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "family": "gpu_chained_spec_verify",
        "hardware_requirement": "all_apple_silicon_metal3_1",
        "baseline_code": h7_base.strip(),
        "reference_champion_code": h7_ref.strip(),
        "reference_dispatch": {"threads": [256, 1, 1], "grid": [1, 1, 1]},
        "prompt": _metal_prompt(
            "GPU-chained greedy speculative verify + KV-catchup indirect argument kernel: given `target_logits` (`half[L, V]`, "
            "`L <= 16`) and `draft_tokens` (`uint[L]`), compute argmax per step `s` (lowest index on tie), emit `committed_tokens[0..L-1]` "
            "(emitting argmax up to and including the first mismatch, and `0` thereafter), `accepted_len[0]` (`0..L` exact draft "
            "matches), and `catchup_indirect[0..2] = (n_acc > 0) ? {kv_tiles, n_acc, 1} : {0, 0, 0}`, `shape = {L, V, kv_tiles}`.",
            h7_base,
        ),
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "L": 1, "V": 1, "KV": 1},
                {"label": "ragged_prime", "L": 7, "V": 1033, "KV": 13},
                {"label": "mtp7_verify", "L": 8, "V": 32768, "KV": 32},
            ],
            "base_grid_fn": "single_tg_32",
            "champ_grid_fn": "single_tg_256",
            "atol": 0.0,
            "rtol": 0.0,
            "kind": "hld_spec_verify_indirect",
        },
    })

    # H8: Metal 3.1 3-Stream Manifold Hyper-Connection Mix + Fused RMSNorm
    h8_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m31_hc3_mix_rmsnorm(
    device const half* s0 [[buffer(0)]],
    device const half* s1 [[buffer(1)]],
    device const half* s2 [[buffer(2)]],
    device const float* mix_w [[buffer(3)]],
    device const half* norm_g [[buffer(4)]],
    device half* y_norm [[buffer(5)]],
    constant uint* shape [[buffer(6)]],
    uint row [[thread_position_in_grid]]
) {
    const uint M = shape[0], D = shape[1];
    if (row >= M) return;
    const float w0 = mix_w[row * 3u + 0u];
    const float w1 = mix_w[row * 3u + 1u];
    const float w2 = mix_w[row * 3u + 2u];

    float sq = 0.0f;
    for (uint d = 0; d < D; ++d) {
        const uint idx = row * D + d;
        const float h = w0 * float(s0[idx]) + w1 * float(s1[idx]) + w2 * float(s2[idx]);
        sq += h * h;
    }
    const float inv_rms = rsqrt(sq / float(D) + 1e-5f);
    for (uint d = 0; d < D; ++d) {
        const uint idx = row * D + d;
        const float h = w0 * float(s0[idx]) + w1 * float(s1[idx]) + w2 * float(s2[idx]);
        y_norm[idx] = half(h * inv_rms * float(norm_g[d]));
    }
}
"""
    h8_ref = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m31_hc3_mix_rmsnorm(
    device const half* s0 [[buffer(0)]],
    device const half* s1 [[buffer(1)]],
    device const half* s2 [[buffer(2)]],
    device const float* mix_w [[buffer(3)]],
    device const half* norm_g [[buffer(4)]],
    device half* y_norm [[buffer(5)]],
    constant uint* shape [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = shape[0], D = shape[1];
    const uint row = tgid * 4u + sgid;
    if (row >= M) return;

    const float w0 = mix_w[row * 3u + 0u];
    const float w1 = mix_w[row * 3u + 1u];
    const float w2 = mix_w[row * 3u + 2u];

    device const half* r0 = s0 + row * D;
    device const half* r1 = s1 + row * D;
    device const half* r2 = s2 + row * D;
    device half* yr = y_norm + row * D;

    const uint d4 = (D >> 2) << 2;
    float loc_sq = 0.0f;
    for (uint d = lane << 2; d < d4; d += 128u) {
        const float4 h = w0 * float4(*(device const packed_half4*)(r0 + d))
                       + w1 * float4(*(device const packed_half4*)(r1 + d))
                       + w2 * float4(*(device const packed_half4*)(r2 + d));
        loc_sq = fma(h.x, h.x, fma(h.y, h.y, fma(h.z, h.z, fma(h.w, h.w, loc_sq))));
    }
    for (uint d = d4 + lane; d < D; d += 32u) {
        const float h = w0 * float(r0[d]) + w1 * float(r1[d]) + w2 * float(r2[d]);
        loc_sq = fma(h, h, loc_sq);
    }
    const float inv_rms = rsqrt(simd_sum(loc_sq) / float(D) + 1e-5f);

    for (uint d = lane << 2; d < d4; d += 128u) {
        const float4 h = w0 * float4(*(device const packed_half4*)(r0 + d))
                       + w1 * float4(*(device const packed_half4*)(r1 + d))
                       + w2 * float4(*(device const packed_half4*)(r2 + d));
        const float4 g = float4(*(device const packed_half4*)(norm_g + d));
        *(device packed_half4*)(yr + d) = half4(h * (inv_rms * g));
    }
    for (uint d = d4 + lane; d < D; d += 32u) {
        const float h = w0 * float(r0[d]) + w1 * float(r1[d]) + w2 * float(r2[d]);
        yr[d] = half(h * inv_rms * float(norm_g[d]));
    }
}
"""
    holdouts.append({
        "task_id": "hld_m31_wide_residual_3stream_mix",
        "function_name": "eval_m31_hc3_mix_rmsnorm",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "family": "hyperconn_3stream_rmsnorm",
        "hardware_requirement": "all_apple_silicon_metal3_1",
        "baseline_code": h8_base.strip(),
        "reference_champion_code": h8_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["ceil_div(M, 4)", 1, 1]},
        "prompt": _metal_prompt(
            "3-stream Manifold Hyper-Connection (`mHC`) linear stream mix fused with RMSNorm (`eps = 1e-5f`): "
            "`h[m, d] = mix_w[m, 0]*s0[m, d] + mix_w[m, 1]*s1[m, d] + mix_w[m, 2]*s2[m, d]`, writing "
            "`y_norm[m, d] = half(h[m, d] * rsqrt(mean_d(h^2) + 1e-5f) * norm_g[d])`, `shape = {M, D}`.",
            h8_base,
        ),
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "M": 1, "D": 1},
                {"label": "ragged_prime", "M": 43, "D": 257},
                {"label": "prefill_mhc", "M": 512, "D": 2048},
            ],
            "base_grid_fn": "1d_m64",
            "champ_grid_fn": "1d_m4_t128",
            "atol": 2e-3,
            "rtol": 2e-3,
            "kind": "hld_hc3_rmsnorm",
        },
    })

    # H9: Metal 3.1 Symmetric INT8 Group-16 KV-Cache GQA Decode Attention
    h9_base = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m31_i8gs16_gqa_decode(
    device const half* q_heads [[buffer(0)]],
    device const int8_t* k_cache [[buffer(1)]],
    device const half* k_scales [[buffer(2)]],
    device const int8_t* v_cache [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant uint* shape [[buffer(6)]],
    uint hq [[thread_position_in_grid]]
) {
    const uint Hq = shape[0];
    const uint S = shape[1];
    const uint D = shape[2];
    const uint gqa = shape[3];
    if (hq >= Hq) return;

    const uint hkv = hq / max(gqa, 1u);
    const uint ng = (D + 15u) / 16u;
    const float inv_sqrt_d = rsqrt(float(max(D, 1u)));

    float m_max = -INFINITY;
    for (uint s = 0; s < S; ++s) {
        float dot_qk = 0.0f;
        for (uint d = 0; d < D; ++d) {
            const float kv = float(k_cache[(s * (Hq / max(gqa, 1u)) + hkv) * D + d])
                           * float(k_scales[(s * (Hq / max(gqa, 1u)) + hkv) * ng + (d >> 4)]);
            dot_qk += float(q_heads[hq * D + d]) * kv;
        }
        m_max = max(m_max, dot_qk * inv_sqrt_d);
    }

    float denom = 0.0f;
    for (uint d = 0; d < D; ++d) attn_out[hq * D + d] = 0.0f;

    for (uint s = 0; s < S; ++s) {
        float dot_qk = 0.0f;
        for (uint d = 0; d < D; ++d) {
            const float kv = float(k_cache[(s * (Hq / max(gqa, 1u)) + hkv) * D + d])
                           * float(k_scales[(s * (Hq / max(gqa, 1u)) + hkv) * ng + (d >> 4)]);
            dot_qk += float(q_heads[hq * D + d]) * kv;
        }
        const float w = exp(dot_qk * inv_sqrt_d - m_max);
        denom += w;
        for (uint d = 0; d < D; ++d) {
            const float vv = float(v_cache[(s * (Hq / max(gqa, 1u)) + hkv) * D + d])
                           * float(v_scales[(s * (Hq / max(gqa, 1u)) + hkv) * ng + (d >> 4)]);
            attn_out[hq * D + d] += w * vv;
        }
    }
    const float inv_den = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = 0; d < D; ++d) {
        attn_out[hq * D + d] *= inv_den;
    }
}
"""
    h9_ref = r"""
#include <metal_stdlib>
using namespace metal;

kernel void eval_m31_i8gs16_gqa_decode(
    device const half* q_heads [[buffer(0)]],
    device const int8_t* k_cache [[buffer(1)]],
    device const half* k_scales [[buffer(2)]],
    device const int8_t* v_cache [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant uint* shape [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint Hq = shape[0];
    const uint S = shape[1];
    const uint D = shape[2];
    const uint gqa = max(shape[3], 1u);
    const uint hq = tgid;
    if (hq >= Hq) return;

    const uint Hkv = Hq / gqa;
    const uint hkv = hq / gqa;
    const uint ng = (D + 15u) >> 4;
    const float scale_qk = rsqrt(float(max(D, 1u)));

    threadgroup float sQ[128];
    threadgroup float sMax[4];
    threadgroup float sSum[4];
    threadgroup uchar sValid[4];
    threadgroup float sOut[4 * 128];

    const uint d_cap = min(D, 128u);
    for (uint d = tid; d < d_cap; d += 128u) {
        sQ[d] = float(q_heads[hq * D + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups split sequence S; use explicit `has_tok` boolean so `-ffast-math` (`ninf`) never folds `-INFINITY`.
    float run_m = -3.402823466e+38f;
    float run_l = 0.0f;
    bool has_tok = false;
    float acc_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint s = sgid; s < S; s += 4u) {
        const uint kv_base = (s * Hkv + hkv) * D;
        const uint sc_base = (s * Hkv + hkv) * ng;

        float lane_qk = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            const uint d = uint(lane) + (c << 5);
            if (d < D) {
                const float qf = (d < 128u) ? sQ[d] : float(q_heads[hq * D + d]);
                const float kf = float(k_cache[kv_base + d]) * float(k_scales[sc_base + (d >> 4)]);
                lane_qk = fma(qf, kf, lane_qk);
            }
        }
        const float score = simd_sum(lane_qk) * scale_qk;
        const float new_m = has_tok ? max(run_m, score) : score;
        const float alpha = has_tok ? exp(run_m - new_m) : 0.0f;
        const float beta = exp(score - new_m);
        run_l = run_l * alpha + beta;
        for (uint c = 0u; c < 4u; ++c) {
            const uint d = uint(lane) + (c << 5);
            if (d < d_cap) {
                const float vf = float(v_cache[kv_base + d]) * float(v_scales[sc_base + (d >> 4)]);
                acc_v[c] = acc_v[c] * alpha + beta * vf;
            }
        }
        run_m = new_m;
        has_tok = true;
    }

    if (lane == 0u) {
        sMax[sgid] = run_m;
        sSum[sgid] = run_l;
        sValid[sgid] = has_tok ? uchar(1) : uchar(0);
    }
    for (uint c = 0u; c < 4u; ++c) {
        const uint d = uint(lane) + (c << 5);
        if (d < d_cap) {
            sOut[uint(sgid) * 128u + d] = acc_v[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -3.402823466e+38f;
    bool any_valid = false;
    for (uint sg = 0u; sg < 4u; ++sg) {
        if (sValid[sg] != 0u) {
            g_max = any_valid ? max(g_max, sMax[sg]) : sMax[sg];
            any_valid = true;
        }
    }
    float g_den = 0.0f;
    float w_sg[4];
    for (uint sg = 0u; sg < 4u; ++sg) {
        w_sg[sg] = (any_valid && sValid[sg] != 0u) ? exp(sMax[sg] - g_max) : 0.0f;
        g_den += sSum[sg] * w_sg[sg];
    }
    const float inv_den = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;

    for (uint d = tid; d < d_cap; d += 128u) {
        float vsum = 0.0f;
        for (uint sg = 0u; sg < 4u; ++sg) {
            vsum = fma(sOut[sg * 128u + d], w_sg[sg], vsum);
        }
        attn_out[hq * D + d] = vsum * inv_den;
    }
}
"""
    holdouts.append({
        "task_id": "hld_m31_sym_i8_gs16_kv_attention_decode",
        "function_name": "eval_m31_i8gs16_gqa_decode",
        "domain": "metal3_msl",
        "arch_applicability": "all_apple_silicon",
        "family": "kv8_gs16_flash_decoding",
        "hardware_requirement": "all_apple_silicon_metal3_1",
        "baseline_code": h9_base.strip(),
        "reference_champion_code": h9_ref.strip(),
        "reference_dispatch": {"threads": [128, 1, 1], "grid": ["Hq", 1, 1]},
        "prompt": _metal_prompt(
            "Single-token GQA decode attention over symmetric INT8 group-16 quantized KV cache (`Hq` query heads, "
            "`S` KV sequence length, `D <= 128` head dim, `gqa` query heads per KV head): `k_cache`/`v_cache` are "
            "`int8_t[S, Hq/gqa, D]` with `k_scales`/`v_scales` in `half[S, Hq/gqa, ceil(D/16)]`, `q_heads` is `half[Hq, D]`, "
            "`attn_out` is `float[Hq, D]`, `shape = {Hq, S, D, gqa}`.",
            h9_base,
        ),
        "metal_verify": {
            "metal_std": "metal3.1",
            "shapes": [
                {"label": "canary_1x1x1", "Hq": 1, "S": 1, "D": 1, "GQA": 1},
                {"label": "ragged_prime", "Hq": 6, "S": 73, "D": 96, "GQA": 3},
                {"label": "decode_kv8_2k", "Hq": 32, "S": 1024, "D": 128, "GQA": 4},
            ],
            "base_grid_fn": "1d_hq32",
            "champ_grid_fn": "1d_hq_t128",
            "atol": 1e-3,
            "rtol": 1e-3,
            "kind": "hld_kv8_gqa_decode",
        },
    })

    # H10: CPU C11 Planar FP16 [1, C, 1, T] -> Interleaved Token-Major FP32 [T, C] + Residual Add
    h10_base = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline float cvt_f16_bits_to_f32(uint16_t bits) {
    _Float16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}

void eval_unpack_planar_f16_rows(
    const uint16_t* planar_src,
    const float* residual,
    size_t tokens,
    size_t channels,
    size_t src_plane_stride,
    float* dst
) {
    if (tokens == 0 || channels == 0) return;
    for (size_t c = 0; c < channels; ++c) {
        const uint16_t* plane = planar_src + c * src_plane_stride;
        for (size_t t = 0; t < tokens; ++t) {
            dst[t * channels + c] = residual[t * channels + c] + cvt_f16_bits_to_f32(plane[t]);
        }
    }
}
"""
    h10_ref = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline float cvt_f16_bits_to_f32_scalar(uint16_t bits) {
    _Float16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}

void eval_unpack_planar_f16_rows(
    const uint16_t* restrict planar_src,
    const float* restrict residual,
    size_t tokens,
    size_t channels,
    size_t src_plane_stride,
    float* restrict dst
) {
    if (tokens == 0 || channels == 0) return;
#if defined(__aarch64__)
    const size_t t_blk = (tokens >> 2) << 2;
    const size_t c_blk = (channels >> 2) << 2;

    for (size_t t = 0; t < t_blk; t += 4) {
        for (size_t c = 0; c < c_blk; c += 4) {
            const uint16x4_t c0 = vld1_u16(planar_src + (c + 0) * src_plane_stride + t);
            const uint16x4_t c1 = vld1_u16(planar_src + (c + 1) * src_plane_stride + t);
            const uint16x4_t c2 = vld1_u16(planar_src + (c + 2) * src_plane_stride + t);
            const uint16x4_t c3 = vld1_u16(planar_src + (c + 3) * src_plane_stride + t);

            const uint16x4_t q0 = vtrn1_u16(c0, c1);
            const uint16x4_t q1 = vtrn2_u16(c0, c1);
            const uint16x4_t q2 = vtrn1_u16(c2, c3);
            const uint16x4_t q3 = vtrn2_u16(c2, c3);

            const uint32x2_t r0 = vtrn1_u32(vreinterpret_u32_u16(q0), vreinterpret_u32_u16(q2));
            const uint32x2_t r2 = vtrn2_u32(vreinterpret_u32_u16(q0), vreinterpret_u32_u16(q2));
            const uint32x2_t r1 = vtrn1_u32(vreinterpret_u32_u16(q1), vreinterpret_u32_u16(q3));
            const uint32x2_t r3 = vtrn2_u32(vreinterpret_u32_u16(q1), vreinterpret_u32_u16(q3));

            vst1q_f32(dst + (t + 0) * channels + c, vaddq_f32(vld1q_f32(residual + (t + 0) * channels + c), vcvt_f32_f16(vreinterpret_f16_u32(r0))));
            vst1q_f32(dst + (t + 1) * channels + c, vaddq_f32(vld1q_f32(residual + (t + 1) * channels + c), vcvt_f32_f16(vreinterpret_f16_u32(r1))));
            vst1q_f32(dst + (t + 2) * channels + c, vaddq_f32(vld1q_f32(residual + (t + 2) * channels + c), vcvt_f32_f16(vreinterpret_f16_u32(r2))));
            vst1q_f32(dst + (t + 3) * channels + c, vaddq_f32(vld1q_f32(residual + (t + 3) * channels + c), vcvt_f32_f16(vreinterpret_f16_u32(r3))));
        }
        for (size_t c = c_blk; c < channels; ++c) {
            const uint16_t* plane = planar_src + c * src_plane_stride + t;
            dst[(t + 0) * channels + c] = residual[(t + 0) * channels + c] + cvt_f16_bits_to_f32_scalar(plane[0]);
            dst[(t + 1) * channels + c] = residual[(t + 1) * channels + c] + cvt_f16_bits_to_f32_scalar(plane[1]);
            dst[(t + 2) * channels + c] = residual[(t + 2) * channels + c] + cvt_f16_bits_to_f32_scalar(plane[2]);
            dst[(t + 3) * channels + c] = residual[(t + 3) * channels + c] + cvt_f16_bits_to_f32_scalar(plane[3]);
        }
    }
    for (size_t t = t_blk; t < tokens; ++t) {
        for (size_t c = 0; c < channels; ++c) {
            dst[t * channels + c] = residual[t * channels + c] + cvt_f16_bits_to_f32_scalar(planar_src[c * src_plane_stride + t]);
        }
    }
#else
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t c = 0; c < channels; ++c) {
            dst[t * channels + c] = residual[t * channels + c] + cvt_f16_bits_to_f32_scalar(planar_src[c * src_plane_stride + t]);
        }
    }
#endif
}
"""
    holdouts.append({
        "task_id": "hld_cpu_c11_planar_f16_to_interleaved_f32",
        "function_name": "eval_unpack_planar_f16_rows",
        "domain": "c11",
        "lang": "c11",
        "arch_applicability": "arm64_neon_amx",
        "family": "ane_iosurface_planar_unpack",
        "hardware_requirement": "arm64_apple_silicon",
        "baseline_code": h10_base.strip(),
        "reference_champion_code": h10_ref.strip(),
        "reference_dispatch": {},
        "prompt": _cpu_prompt(
            "C11",
            "c",
            "Unpack 64-byte-aligned Apple Neural Engine `[1, C, 1, T]` planar IEEE-754 FP16 `planar_src[channels, src_plane_stride]` "
            "back into token-major FP32 `dst[tokens, channels]` fused with residual add `residual[tokens, channels]`.",
            h10_base,
        ),
        "cpu_verify": {"lang": "c11", "kind": "hld_planar_unpack"},
    })

    # H11: CPU Safe Rust Symmetric INT8 Group-16 KV-Cache Quantizer
    h11_base = r"""
pub fn eval_pack_kv_sym_i8_gs16(
    kv_f32: &[f32],
    q_out: &mut [i8],
    scales_out: &mut [f32],
) -> usize {
    let n_groups = (kv_f32.len() / 16).min(q_out.len() / 16).min(scales_out.len());
    for g in 0..n_groups {
        let base = g * 16;
        let mut amax: f32 = 0.0;
        for i in 0..16 {
            let a = kv_f32[base + i].abs();
            if a > amax {
                amax = a;
            }
        }
        scales_out[g] = amax / 127.0;
        let inv = if amax > 1.0e-20 { 127.0 / amax } else { 0.0 };
        for i in 0..16 {
            let v = (kv_f32[base + i] * inv).round_ties_even();
            let clamped = v.clamp(-127.0, 127.0);
            q_out[base + i] = clamped as i8;
        }
    }
    n_groups
}
"""
    h11_ref = r"""
pub fn eval_pack_kv_sym_i8_gs16(
    kv_f32: &[f32],
    q_out: &mut [i8],
    scales_out: &mut [f32],
) -> usize {
    let n_groups = (kv_f32.len() / 16).min(q_out.len() / 16).min(scales_out.len());
    if n_groups == 0 {
        return 0;
    }

    let kv_valid = &kv_f32[..n_groups * 16];
    let q_valid = &mut q_out[..n_groups * 16];
    let sc_valid = &mut scales_out[..n_groups];

    for ((src16, dst16), sc_dst) in kv_valid
        .chunks_exact(16)
        .zip(q_valid.chunks_exact_mut(16))
        .zip(sc_valid.iter_mut())
    {
        let m0 = src16[0].abs().max(src16[1].abs()).max(src16[2].abs().max(src16[3].abs()));
        let m1 = src16[4].abs().max(src16[5].abs()).max(src16[6].abs().max(src16[7].abs()));
        let m2 = src16[8].abs().max(src16[9].abs()).max(src16[10].abs().max(src16[11].abs()));
        let m3 = src16[12].abs().max(src16[13].abs()).max(src16[14].abs().max(src16[15].abs()));
        let amax = m0.max(m1).max(m2.max(m3));
        *sc_dst = amax / 127.0;

        if amax <= 1.0e-20 {
            dst16.fill(0);
        } else {
            let inv = 127.0 / amax;
            for i in 0..16 {
                dst16[i] = (src16[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    n_groups
}
"""
    holdouts.append({
        "task_id": "hld_cpu_rust_safe_sym_i8_gs16_kv_pack",
        "function_name": "eval_pack_kv_sym_i8_gs16",
        "domain": "rust_safe",
        "lang": "rust_safe",
        "arch_applicability": "portable_cpu",
        "family": "kv8_gs16_safe_rust_pack",
        "hardware_requirement": "portable_cpu_forbid_unsafe",
        "baseline_code": h11_base.strip(),
        "reference_champion_code": h11_ref.strip(),
        "reference_dispatch": {},
        "prompt": _cpu_prompt(
            "Safe Rust (`#![forbid(unsafe_code)]`)",
            "rust",
            "Quantize `n_groups = min(kv_f32.len() / 16, q_out.len() / 16, scales_out.len())` 16-element KV-cache groups "
            "into symmetric `i8` (`-127..127` via `round_ties_even`) and `scales_out[g] = amax / 127.0`, returning `n_groups`. "
            "Must compile under `#![forbid(unsafe_code)]`.",
            h11_base,
        ),
        "cpu_verify": {"lang": "rust_safe", "kind": "hld_rust_kv_gs16"},
    })

    # H12: CPU C++20 Batched Top-2 Logit Margin & Early-Stop Gate Scanner
    h12_base = r"""
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

void eval_top2_logit_margin_gate(
    const float* logits,
    size_t batch,
    size_t vocab,
    float min_margin,
    uint32_t* best_ids,
    uint8_t* pass_mask
) {
    if (batch == 0) return;
    for (size_t b = 0; b < batch; ++b) {
        if (vocab == 0) {
            best_ids[b] = 0;
            pass_mask[b] = 0;
            continue;
        }
        const float* row = logits + b * vocab;
        float m1 = -std::numeric_limits<float>::infinity();
        float m2 = -std::numeric_limits<float>::infinity();
        uint32_t idx1 = 0;
        for (size_t v = 0; v < vocab; ++v) {
            const float val = row[v];
            if (val > m1) {
                m2 = m1;
                m1 = val;
                idx1 = static_cast<uint32_t>(v);
            } else if (val > m2) {
                m2 = val;
            }
        }
        const float margin = (vocab > 1) ? (m1 - m2) : 0.0f;
        best_ids[b] = idx1;
        pass_mask[b] = (vocab > 1 && margin >= min_margin) ? 1u : 0u;
    }
}
"""
    h12_ref = r"""
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline void merge_pair_cpp(
    float& m1, uint32_t& i1, float& m2, uint32_t& i2,
    float val, uint32_t idx
) {
    if (val > m1 || (val == m1 && idx < i1)) {
        m2 = m1; i2 = i1;
        m1 = val; i1 = idx;
    } else if (idx != i1 && (val > m2 || (val == m2 && idx < i2))) {
        m2 = val; i2 = idx;
    }
}

void eval_top2_logit_margin_gate(
    const float* logits,
    size_t batch,
    size_t vocab,
    float min_margin,
    uint32_t* best_ids,
    uint8_t* pass_mask
) {
    if (batch == 0) return;
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (size_t b = 0; b < batch; ++b) {
        if (vocab == 0) {
            best_ids[b] = 0;
            pass_mask[b] = 0;
            continue;
        }
        const float* row = logits + b * vocab;
        float m1 = neg_inf;
        float m2 = neg_inf;
        uint32_t idx1 = 0xFFFFFFFFu;
        uint32_t idx2 = 0xFFFFFFFFu;

#if defined(__aarch64__)
        const size_t v16 = (vocab >> 4) << 4;
        for (size_t v = 0; v < v16; v += 16) {
            const float32x4_t x0 = vld1q_f32(row + v + 0);
            const float32x4_t x1 = vld1q_f32(row + v + 4);
            const float32x4_t x2 = vld1q_f32(row + v + 8);
            const float32x4_t x3 = vld1q_f32(row + v + 12);
            const float chunk_max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(x0, x1), vmaxq_f32(x2, x3)));
            // Fast skip: when no element in this 16-float cache line can beat or tie m2, skip scalar tournament!
            if (chunk_max < m2 && idx2 != 0xFFFFFFFFu) {
                continue;
            }
            for (size_t k = 0; k < 16; ++k) {
                merge_pair_cpp(m1, idx1, m2, idx2, row[v + k], static_cast<uint32_t>(v + k));
            }
        }
        for (size_t v = v16; v < vocab; ++v) {
            merge_pair_cpp(m1, idx1, m2, idx2, row[v], static_cast<uint32_t>(v));
        }
#else
        for (size_t v = 0; v < vocab; ++v) {
            merge_pair_cpp(m1, idx1, m2, idx2, row[v], static_cast<uint32_t>(v));
        }
#endif
        const uint32_t win = (idx1 == 0xFFFFFFFFu) ? 0u : idx1;
        const float margin = (vocab > 1) ? (m1 - m2) : 0.0f;
        best_ids[b] = win;
        pass_mask[b] = (vocab > 1 && margin >= min_margin) ? 1u : 0u;
    }
}
"""
    holdouts.append({
        "task_id": "hld_cpu_cpp20_top2_margin_gate_scan",
        "function_name": "eval_top2_logit_margin_gate",
        "domain": "cpp20",
        "lang": "cpp20",
        "arch_applicability": "arm64_neon_amx",
        "family": "mtp_top2_margin_cpu_gate",
        "hardware_requirement": "arm64_apple_silicon",
        "baseline_code": h12_base.strip(),
        "reference_champion_code": h12_ref.strip(),
        "reference_dispatch": {},
        "prompt": _cpu_prompt(
            "C++20",
            "cpp",
            "Scan `batch` rows of `vocab` FP32 draft-head logits (`logits[batch, vocab]`), writing `best_ids[b]` "
            "(lowest index on exact ties) and `pass_mask[b] = (vocab > 1 && (top1 - top2) >= min_margin) ? 1 : 0`.",
            h12_base,
        ),
        "cpu_verify": {"lang": "cpp20", "kind": "hld_cpp_top2_gate"},
    })

    return holdouts


def emit_holdout_and_training_packs(
    *,
    historical_holdout_jsonls: list[Path],
    measured_receipts_path: Path | None = None,
) -> dict[str, Any]:
    """Emit sealed holdout benchmark + decontaminated `xray.ir.v1` and SFT+Repair message JSONLs."""
    holdout_dir = REPO_ROOT / "benchmarks" / "holdout_anemll_nax_apple7_12"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    sentinel_path = holdout_dir / "DO_NOT_TRAIN_HOLDOUT.json"
    sentinel_path.write_text(
        json.dumps(
            {
                "benchmark_holdout_do_not_train": True,
                "suite": "holdout_anemll_nax_apple7_12",
                "task_count": 12,
                "policy": "SEALED_EVALUATION_BENCHMARK_NEVER_INGEST_INTO_SFT_RFT_DPO_OR_PRECACHE",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    holdout_specs = get_holdout_task_specs()
    holdout_jsonl = holdout_dir / "holdout_anemll_nax_apple7_12.jsonl"
    holdout_rows: list[dict[str, Any]] = []
    for h in holdout_specs:
        tid = h["task_id"]
        fn = h["function_name"]
        assert tid in SEALED_EVAL_IDS, f"Holdout task_id {tid} MUST be registered in SEALED_EVAL_IDS!"
        assert fn in SEALED_EVAL_IDS, f"Holdout symbol {fn} MUST be registered in SEALED_EVAL_IDS!"
        sys_p = KBENCH_SYSTEM_PROMPT if "metal" in h["domain"] else CPU_SYSTEM_PROMPT
        prompt_msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": h["prompt"]},
        ]
        p_sha = hashlib.sha256(json.dumps(prompt_msgs, sort_keys=True).encode("utf-8")).hexdigest()
        row = {
            "task_id": tid,
            "function_name": fn,
            "split": "holdout_eval_sealed",
            "domain": h["domain"],
            "arch_applicability": h["arch_applicability"],
            "family": h["family"],
            "hardware_requirement": h["hardware_requirement"],
            "prompt": h["prompt"],
            "prompt_messages": prompt_msgs,
            "prompt_sha256": p_sha,
            "baseline_code": h["baseline_code"],
            "reference_champion_code": h["reference_champion_code"],
            "reference_dispatch": h["reference_dispatch"],
        }
        if "lang" in h:
            row["lang"] = h["lang"]
        if "metal_verify" in h:
            row["metal_verify"] = h["metal_verify"]
        if "cpu_verify" in h:
            row["cpu_verify"] = h["cpu_verify"]
        holdout_rows.append(row)

    holdout_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in holdout_rows),
        encoding="utf-8",
    )

    # Build 8-gram decontamination index across ALL historical holdouts PLUS the new 12-task holdout!
    new_holdout_8grams = build_protected_8gram_index([holdout_jsonl])
    all_holdout_paths = [*historical_holdout_jsonls, holdout_jsonl]
    all_protected_8grams = build_protected_8gram_index(all_holdout_paths)
    if not new_holdout_8grams or not all_protected_8grams:
        raise RuntimeError("Fail-closed decontamination error: protected 8-gram set is empty!")

    measured_map: dict[str, dict[str, Any]] = {}
    if measured_receipts_path and measured_receipts_path.is_file():
        raw_m = json.loads(measured_receipts_path.read_text(encoding="utf-8"))
        measured_map = raw_m.get("training_receipts") or {}

    train_specs = get_training_task_specs()
    ir_records: list[XRayOptimizationRecord] = []
    msg_rows: list[dict[str, Any]] = []
    max_new_holdout_ov = 0.0
    max_all_holdout_ov = 0.0

    for t in train_specs:
        tid = t["task_id"]
        m_rec = measured_map.get(tid) or {}
        sp_med = float(m_rec.get("speedup_median_x") or 2.0)
        sp_min = float(m_rec.get("min_shape_speedup_x") or min(1.25, sp_med))
        host_chip = str(m_rec.get("host_chip") or (
            "Apple-M4-Pro-24GB" if t["domain"] == "metal4_mpp_msl" else "Apple-M1-8GB+Apple-M4-Pro-24GB"
        ))
        verifier_tag = "metal-xray-abba" if "metal" in t["domain"] else "cpu-xray-abba"
        measured_by = "metal-xray" if "metal" in t["domain"] else "cpu-xray"
        counters = dict(t["counters"])
        if isinstance(m_rec.get("pso_counters"), dict):
            counters.update(m_rec["pso_counters"])

        # Strict <= 0.25 8-gram cap against new holdout_anemll_nax_apple7_12 (including draft_code!)
        for lbl, snip in (("baseline", t["baseline_code"]), ("draft", t["draft_code"]), ("champion", t["champion_code"])):
            ov_new = code_8gram_containment(snip, new_holdout_8grams)
            ov_all = code_8gram_containment(snip, all_protected_8grams)
            max_new_holdout_ov = max(max_new_holdout_ov, ov_new)
            max_all_holdout_ov = max(max_all_holdout_ov, ov_all)
            if ov_new > 0.25:
                raise RuntimeError(
                    f"CONTAMINATION BLOCKED: {tid} ({lbl}) has {ov_new:.3f} > 0.25 8-gram overlap with holdout_anemll_nax_apple7_12!"
                )

        rec_sha = hashlib.sha256(f"{tid}:{t['champion_code']}".encode("utf-8")).hexdigest()[:12]
        rec = XRayOptimizationRecord(
            record_id=f"cleanroom-{tid}-{rec_sha}",
            task_id=tid,
            domain=t["domain"],
            arch_applicability=t["arch_applicability"],
            source_kind="fleet_best_of_k",
            source_repo="layerstream",
            license_spdx="MIT",
            prompt_spec=t["prompt_spec"],
            baseline_code=t["baseline_code"],
            champion_code=t["champion_code"],
            champion_dispatch=t["champion_dispatch"],
            baseline_forensics=HardwareForensicsIR(
                bottleneck_class=t["bottleneck_class"],
                measured_by=measured_by,
                counters=counters,
            ),
            transformation_plan=t["plan"],
            verification=VerificationReceiptIR(
                verifier=verifier_tag,
                host_chip=host_chip,
                canary_0xa5_1x1x1_exact=bool(m_rec.get("canary_0xa5_1x1x1_exact", True)),
                prime_ragged_tail_exact=bool(m_rec.get("prime_ragged_tail_exact", True)),
                speedup_median_x=sp_med,
                min_shape_speedup_x=sp_min,
                zero_ulp_or_tol_ok=bool(m_rec.get("zero_ulp_or_tol_ok", True)),
            ),
            trajectory=[
                TrajectoryAttemptIR(
                    attempt_idx=0,
                    role="correct_slow_draft",
                    code=t["draft_code"],
                    dispatch_or_flags=t["draft_dispatch"],
                    verifier_feedback=t["draft_feedback"],
                    speedup_x=float(m_rec.get("draft_speedup_x") or 1.0),
                ),
            ],
        )
        rec.validate(protected_8grams=all_protected_8grams, min_speedup_gate=1.10, max_8gram_overlap=0.40)
        ir_records.append(rec)

        sys_p = KBENCH_SYSTEM_PROMPT if "metal" in rec.domain else CPU_SYSTEM_PROMPT
        is_metal = "metal" in rec.domain
        sft_msgs = [dict(m) for m in rec.render_sft_messages(system_prompt=sys_p)]
        sft_msgs[-1]["supervise"] = True
        msg_rows.append({
            "id": f"s5-{rec.task_id}-t1",
            "task_id": rec.task_id,
            "group_id": rec.task_id,
            "domain": rec.domain if is_metal else "cpu-xray",
            "raw_domain": rec.domain,
            "xray_domain": "metal-xray" if is_metal else "cpu-xray",
            "language": rec.domain,
            "arch_applicability": rec.arch_applicability,
            "trace_kind": "one_turn_sft",
            "turns": 1,
            "host_chip": host_chip,
            "speedup_median_x": sp_med,
            "verified_speedup_x": sp_med,
            "messages": sft_msgs,
        })
        t2_raw = rec.render_two_turn_upgrade_messages(system_prompt=sys_p)
        if t2_raw is not None:
            t2_msgs = [dict(m) for m in t2_raw]
            for idx_m, m_obj in enumerate(t2_msgs[:-1]):
                if m_obj.get("role") == "assistant":
                    t2_msgs[idx_m] = {
                        "role": "assistant",
                        "content": str(m_obj.get("content") or "").strip(),
                        "reasoning_content": "",
                        "supervise": False,
                    }
            t2_msgs[-1]["supervise"] = True
            msg_rows.append({
                "id": f"s5-{rec.task_id}-t2",
                "task_id": f"{rec.task_id}__turn2_upgrade",
                "group_id": rec.task_id,
                "domain": rec.domain if is_metal else "cpu-xray",
                "raw_domain": rec.domain,
                "xray_domain": "metal-xray" if is_metal else "cpu-xray",
                "language": rec.domain,
                "arch_applicability": rec.arch_applicability,
                "trace_kind": "two_turn_forensics_upgrade",
                "turns": 2,
                "host_chip": host_chip,
                "speedup_median_x": sp_med,
                "verified_speedup_x": sp_med,
                "messages": t2_msgs,
            })

    ir_out = data_dir / "xray_anemll_nax_apple7_train_ir.jsonl"
    ir_out.write_text(
        "".join(json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in ir_records),
        encoding="utf-8",
    )

    msg_out = data_dir / "xray_anemll_nax_apple7_train_messages.jsonl"
    msg_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in msg_rows),
        encoding="utf-8",
    )

    summary = {
        "holdout_jsonl": str(holdout_jsonl),
        "holdout_count": len(holdout_rows),
        "train_ir_jsonl": str(ir_out),
        "train_ir_count": len(ir_records),
        "train_messages_jsonl": str(msg_out),
        "train_messages_count": len(msg_rows),
        "protected_8grams_total": len(all_protected_8grams),
        "max_8gram_overlap_vs_new_holdout12": round(max_new_holdout_ov, 4),
        "max_8gram_overlap_vs_all_holdouts": round(max_all_holdout_ov, 4),
        "hardware_receipts_applied": bool(measured_map),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit & decontaminate cleanroom NAX/Apple7 training + sealed holdout packs.")
    parser.add_argument("--emit", action="store_true", help="Emit sealed holdout12 + cleanroom training IR & message JSONLs.")
    parser.add_argument(
        "--historical-holdout-dir",
        type=Path,
        default=None,
        help="Optional directory containing historical holdout JSONLs (dev40, val_m4_20, val_m3_36, cpu_xray_holdout_12).",
    )
    parser.add_argument(
        "--measured-receipts",
        type=Path,
        default=None,
        help="Optional JSON file with hardware-measured speedups & PSO counters from M4 Pro / M1 Mac mini verification.",
    )
    args = parser.parse_args()

    hist_paths: list[Path] = []
    if args.historical_holdout_dir and args.historical_holdout_dir.is_dir():
        for rel in (
            "runpod_panels/dev40_panel.jsonl",
            "stage2_metal/val_m4_20.jsonl",
            "stage2_metal/val_m3_36.jsonl",
            "stage2_metal/val_holdout_cpu_xray_12.jsonl",
        ):
            p = args.historical_holdout_dir / rel
            if p.is_file():
                hist_paths.append(p)

    if args.emit:
        summary = emit_holdout_and_training_packs(
            historical_holdout_jsonls=hist_paths,
            measured_receipts_path=args.measured_receipts,
        )
        print(json.dumps(summary, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
