#!/usr/bin/env python3
"""Build and QEMU/MCA/ABBA-verify:
  1. Sealed 12-task benchmark `benchmarks/holdout_cpu_xray_embedded_12/holdout_cpu_xray_embedded_12.jsonl`
     (`3x Raspberry Pi 3 Cortex-A53`, `3x Raspberry Pi 5 Cortex-A76`, `3x ESP32-C3 RV32IMC Zero-FPU`,
      `3x Compact 32-Bit SWAR / Tile Indexing`) + `DO_NOT_TRAIN_HOLDOUT.json`.
  2. Clean 36-row execution-verified & 8-suite-decontaminated additive cross-hardware training booster
     (`scratch/zero_regression_v1/embedded_cpu_xray_additive_booster_36.jsonl`, 24 Turn-1 + 12 Turn-2 repairs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")
XRAY_SRC = DEFAULT_SCRATCH / "metal_xray_ane_checkout/src"

for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(XRAY_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cpu_xray.cpu_profiles import render_cpu_idiom_sheet, resolve_cpu_profile  # noqa: E402
from cpu_xray.embedded_targets import emulate_embedded_candidate  # noqa: E402
from layerstream.zero_regression_gate import verify_zero_regression_training_corpus  # noqa: E402
from run_zero_regression_fleet_supervisor import get_all_7_protected_suite_paths  # noqa: E402

SYSTEM_PROMPT_EMBEDDED = (
    "You are an additive cross-hardware systems & DSP C11 optimization engineer for `cpu-xray`. "
    "Optimize the target hot C11 routine for the specified embedded/SBC CPU (`Raspberry Pi` Cortex-A53/A76 or "
    "`ESP32-C3` 32-bit RV32IMC zero-FPU MCU) while preserving 100% bit-exact output across all prime/odd lengths "
    "and unaligned byte offsets AND causing zero performance regression (`>= 0.96x`) on modern 64-bit host CPUs "
    "by using additive `#if defined(__aarch64__) ... #else ... #endif` target guards where appropriate. "
    "Never use `float`/`double` or dynamic heap allocation (`malloc`/`calloc`) on zero-FPU MCUs. "
    "Emit one self-contained ```c fenced code block defining only helper tables/routines and the requested C11 routine."
)


def _make_prompt(fn_name: str, target: str, abi: str, summary: str, baseline_code: str) -> str:
    prof = resolve_cpu_profile({"rpi3": "rpi3", "rpi5": "rpi5", "esp32c3": "esp32c3"}[target])
    idiom = render_cpu_idiom_sheet(prof, lang="c")
    sig = (
        f"uint64_t {fn_name}(const uint8_t *inp, size_t n)"
        if abi == "byte_reduce"
        else f"size_t {fn_name}(const uint8_t *inp, size_t n, uint8_t *out)"
    )
    return (
        f"Optimize C11 routine `{sig}` for target `{target}` ({prof.display_name}).\n\n"
        f"Goal: {summary}\n\n"
        f"{idiom}\n\n"
        "Requirements:\n"
        "1. Bit-exact parity with baseline across all lengths (`0, 1, 2, 7, 15, 31, 63, 64, 79, 521, 2048`) and unaligned pointers (`off = 0..7`).\n"
        "2. Additive cross-hardware safety: use `#if defined(__aarch64__)` (or `#if defined(__ARM_FEATURE_DOTPROD)`) alongside portable/32-bit `#else` code so modern 64-bit CPUs do not regress (`>= 0.96x`).\n"
        "3. Respect embedded footprint & zero-soft-float rules (no `float`/`double`, no `malloc`/`calloc`, hot tables `<= 1 KiB`).\n\n"
        f"Baseline C11 implementation:\n```c\n{baseline_code.strip()}\n```\n"
    )


def build_12_holdout_tasks() -> list[dict[str, Any]]:
    raw_specs: list[dict[str, Any]] = [
        # --- Regime 1: Raspberry Pi 3 / Zero 2W (`rpi3`, Cortex-A53 dual-issue in-order) ---
        {
            "task_id": "emb_rpi3_01_rgb565_luma",
            "target": "rpi3",
            "regime": "rpi3_cortex_a53",
            "abi": "byte_reduce",
            "function_name": "rgb565_bt601_luma_sum",
            "summary": "Sum integer BT.601 luma `((r5 * 19 + g6 * 38 + b5 * 7) >> 4)` across `n / 2` little-endian 16-bit RGB565 pixels (plus trailing byte if `n` is odd).",
            "baseline_code": r"""
uint64_t rgb565_bt601_luma_sum(const uint8_t *inp, size_t n) {
    uint64_t acc = 0;
    size_t pairs = n / 2;
    for (size_t k = 0; k < pairs; ++k) {
        uint16_t px = (uint16_t)inp[2 * k] | ((uint16_t)inp[2 * k + 1] << 8);
        uint32_t b5 = px & 31u;
        uint32_t g6 = (px >> 5) & 63u;
        uint32_t r5 = (px >> 11) & 31u;
        uint32_t y = 0;
        for (uint32_t t = 0; t < 19u; ++t) y += r5;
        for (uint32_t t = 0; t < 38u; ++t) y += g6;
        for (uint32_t t = 0; t < 7u; ++t) y += b5;
        acc += (uint64_t)(y >> 4);
    }
    if ((n & 1u) != 0u) {
        acc += (uint64_t)inp[n - 1];
    }
    return acc;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

uint64_t rgb565_bt601_luma_sum(const uint8_t *inp, size_t n) {
    uint64_t acc = 0;
    size_t pairs = n >> 1;
    size_t k = 0;
#if defined(__aarch64__)
    uint32x4_t sum0 = vdupq_n_u32(0);
    uint32x4_t sum1 = vdupq_n_u32(0);
    const uint16x8_t m5 = vdupq_n_u16(31);
    const uint16x8_t m6 = vdupq_n_u16(63);
    for (; k + 16 <= pairs; k += 16) {
        uint8x16x2_t raw0 = vld2q_u8(inp + 2 * k);
        uint16x8_t p0_lo = vorrq_u16(vmovl_u8(vget_low_u8(raw0.val[0])), vshlq_n_u16(vmovl_u8(vget_low_u8(raw0.val[1])), 8));
        uint16x8_t p0_hi = vorrq_u16(vmovl_u8(vget_high_u8(raw0.val[0])), vshlq_n_u16(vmovl_u8(vget_high_u8(raw0.val[1])), 8));

        uint16x8_t b0 = vandq_u16(p0_lo, m5);
        uint16x8_t g0 = vandq_u16(vshrq_n_u16(p0_lo, 5), m6);
        uint16x8_t r0 = vshrq_n_u16(p0_lo, 11);
        uint16x8_t y0 = vshrq_n_u16(vmlaq_n_u16(vmlaq_n_u16(vmulq_n_u16(r0, 19), g0, 38), b0, 7), 4);

        uint16x8_t b1 = vandq_u16(p0_hi, m5);
        uint16x8_t g1 = vandq_u16(vshrq_n_u16(p0_hi, 5), m6);
        uint16x8_t r1 = vshrq_n_u16(p0_hi, 11);
        uint16x8_t y1 = vshrq_n_u16(vmlaq_n_u16(vmlaq_n_u16(vmulq_n_u16(r1, 19), g1, 38), b1, 7), 4);

        sum0 = vpadalq_u16(sum0, y0);
        sum1 = vpadalq_u16(sum1, y1);
    }
    acc += (uint64_t)vaddvq_u32(vaddq_u32(sum0, sum1));
#endif
    for (; k < pairs; ++k) {
        uint32_t px = (uint32_t)inp[2 * k] | ((uint32_t)inp[2 * k + 1] << 8);
        uint32_t b5 = px & 31u;
        uint32_t g6 = (px >> 5) & 63u;
        uint32_t r5 = (px >> 11) & 31u;
        acc += (uint64_t)((r5 * 19u + g6 * 38u + b5 * 7u) >> 4);
    }
    if ((n & 1u) != 0u) {
        acc += (uint64_t)inp[n - 1];
    }
    return acc;
}
""",
        },
        {
            "task_id": "emb_rpi3_02_sat_step_filter",
            "target": "rpi3",
            "regime": "rpi3_cortex_a53",
            "abi": "byte_transform",
            "function_name": "zigzag_sat_gain2_u8",
            "summary": "Decode signed zigzag sample `z = (b >> 1) ^ -(int)(b & 1)` for each byte and write `clamp_u8(128 + z * 2)` to `out[0..n)`. Return `n`.",
            "baseline_code": r"""
size_t zigzag_sat_gain2_u8(const uint8_t *inp, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = inp[i];
        int32_t z = ((b & 1u) != 0u) ? -((int32_t)(b >> 1) + 1) : (int32_t)(b >> 1);
        int32_t v = 128 + z * 2;
        if (v < 0) v = 0;
        else if (v > 255) v = 255;
        out[i] = (uint8_t)v;
    }
    return n;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

size_t zigzag_sat_gain2_u8(const uint8_t *inp, size_t n, uint8_t *out) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint8x16_t one = vdupq_n_u8(1);
    const uint8x16_t bias = vdupq_n_u8(128);
    const uint8x16_t two = vdupq_n_u8(2);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t b = vld1q_u8(inp + i);
        uint8x16_t mag2 = vandq_u8(b, vdupq_n_u8(0xFEu));
        uint8x16_t odd = vceqq_u8(vandq_u8(b, one), one);
        uint8x16_t pos = vqaddq_u8(bias, mag2);
        uint8x16_t neg = vqsubq_u8(bias, vqaddq_u8(mag2, two));
        vst1q_u8(out + i, vbslq_u8(odd, neg, pos));
    }
#endif
    for (; i < n; ++i) {
        uint32_t b = inp[i];
        int32_t z = (int32_t)(b >> 1) ^ -(int32_t)(b & 1u);
        int32_t v = 128 + (z << 1);
        v = v < 0 ? 0 : (v > 255 ? 255 : v);
        out[i] = (uint8_t)v;
    }
    return n;
}
""",
        },
        {
            "task_id": "emb_rpi3_03_fir3_grad_energy",
            "target": "rpi3",
            "regime": "rpi3_cortex_a53",
            "abi": "byte_reduce",
            "function_name": "fir3_laplacian_abs_sum",
            "summary": "Compute 1D discrete Laplacian energy `sum_{i=1}^{n-2} |inp[i-1] - 2*inp[i] + inp[i+1]|` (return `0` if `n < 3`).",
            "baseline_code": r"""
uint64_t fir3_laplacian_abs_sum(const uint8_t *inp, size_t n) {
    if (n < 3) return 0;
    uint64_t total = 0;
    for (size_t i = 1; i + 1 < n; ++i) {
        int32_t d = (int32_t)inp[i - 1] - 2 * (int32_t)inp[i] + (int32_t)inp[i + 1];
        if (d < 0) total += (uint64_t)(-d);
        else total += (uint64_t)d;
    }
    return total;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

uint64_t fir3_laplacian_abs_sum(const uint8_t *inp, size_t n) {
    if (n < 3) return 0;
    uint64_t total = 0;
    size_t i = 1;
#if defined(__aarch64__)
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    for (; i + 16 < n; i += 16) {
        uint8x16_t vl = vld1q_u8(inp + i - 1);
        uint8x16_t vc = vld1q_u8(inp + i);
        uint8x16_t vr = vld1q_u8(inp + i + 1);
        uint16x8_t s_lo = vaddl_u8(vget_low_u8(vl), vget_low_u8(vr));
        uint16x8_t c_lo = vshll_n_u8(vget_low_u8(vc), 1);
        uint16x8_t s_hi = vaddl_u8(vget_high_u8(vl), vget_high_u8(vr));
        uint16x8_t c_hi = vshll_n_u8(vget_high_u8(vc), 1);
        acc0 = vpadalq_u16(acc0, vabdq_u16(s_lo, c_lo));
        acc1 = vpadalq_u16(acc1, vabdq_u16(s_hi, c_hi));
    }
    total += (uint64_t)vaddvq_u32(vaddq_u32(acc0, acc1));
#endif
    for (; i + 1 < n; ++i) {
        int32_t d = (int32_t)inp[i - 1] - ((int32_t)inp[i] << 1) + (int32_t)inp[i + 1];
        uint32_t m = (uint32_t)(d >> 31);
        total += (uint64_t)(((uint32_t)d ^ m) - m);
    }
    return total;
}
""",
        },
        # --- Regime 2: Raspberry Pi 5 (`rpi5`, Cortex-A76 ARMv8.2-A DotProd + OoO NEON) ---
        {
            "task_id": "emb_rpi5_04_fir4_udot_corr",
            "target": "rpi5",
            "regime": "rpi5_cortex_a76",
            "abi": "byte_reduce",
            "function_name": "sensor_fir4_weighted_dot",
            "summary": "Compute weighted dot product of `inp[0..n)` against repeating 4-tap sensor weights `{13, 29, 37, 17}` (`sum_{i=0}^{n-1} inp[i] * w[i & 3]`).",
            "baseline_code": r"""
uint64_t sensor_fir4_weighted_dot(const uint8_t *inp, size_t n) {
    static const uint32_t tap[4] = {13u, 29u, 37u, 17u};
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = inp[i];
        uint32_t w = tap[i % 4u];
        uint32_t prod = 0;
        for (uint32_t k = 0; k < w; ++k) prod += v;
        sum += (uint64_t)prod;
    }
    return sum;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

uint64_t sensor_fir4_weighted_dot(const uint8_t *inp, size_t n) {
    static const uint8_t w16_arr[16] = {13,29,37,17, 13,29,37,17, 13,29,37,17, 13,29,37,17};
    uint64_t sum = 0;
    size_t i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    const uint8x16_t kw = vld1q_u8(w16_arr);
    for (; i + 32 <= n; i += 32) {
        acc0 = vdotq_u32(acc0, vld1q_u8(inp + i), kw);
        acc1 = vdotq_u32(acc1, vld1q_u8(inp + i + 16), kw);
    }
    sum += (uint64_t)vaddvq_u32(vaddq_u32(acc0, acc1));
#elif defined(__aarch64__)
    uint32x4_t acc = vdupq_n_u32(0);
    const uint8x16_t kw = vld1q_u8(w16_arr);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t x = vld1q_u8(inp + i);
        acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(x), vget_low_u8(kw)));
        acc = vpadalq_u16(acc, vmull_u8(vget_high_u8(x), vget_high_u8(kw)));
    }
    sum += (uint64_t)vaddvq_u32(acc);
#endif
    for (; i < n; ++i) {
        sum += (uint64_t)inp[i] * (uint64_t)w16_arr[i & 3u];
    }
    return sum;
}
""",
        },
        {
            "task_id": "emb_rpi5_05_ternary_quant",
            "target": "rpi5",
            "regime": "rpi5_cortex_a76",
            "abi": "byte_transform",
            "function_name": "ternary_level_map_u8",
            "summary": "Quantize each input byte into 3 levels: `0` if `b < 85`, `1` if `85 <= b < 170`, `2` if `b >= 170`, writing `out[0..n)` and returning `n`.",
            "baseline_code": r"""
size_t ternary_level_map_u8(const uint8_t *inp, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = inp[i];
        if (b < 85u) out[i] = 0u;
        else if (b < 170u) out[i] = 1u;
        else out[i] = 2u;
    }
    return n;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

size_t ternary_level_map_u8(const uint8_t *inp, size_t n, uint8_t *out) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint8x16_t t0 = vdupq_n_u8(85);
    const uint8x16_t t1 = vdupq_n_u8(170);
    const uint8x16_t z = vdupq_n_u8(0);
    for (; i + 32 <= n; i += 32) {
        uint8x16_t v0 = vld1q_u8(inp + i);
        uint8x16_t v1 = vld1q_u8(inp + i + 16);
        uint8x16_t q0 = vsubq_u8(vsubq_u8(z, vcgeq_u8(v0, t0)), vcgeq_u8(v0, t1));
        uint8x16_t q1 = vsubq_u8(vsubq_u8(z, vcgeq_u8(v1, t0)), vcgeq_u8(v1, t1));
        vst1q_u8(out + i, q0);
        vst1q_u8(out + i + 16, q1);
    }
#endif
    for (; i < n; ++i) {
        uint32_t b = inp[i];
        out[i] = (uint8_t)((b >= 85u) + (b >= 170u));
    }
    return n;
}
""",
        },
        {
            "task_id": "emb_rpi5_06_block16_half_sad",
            "target": "rpi5",
            "regime": "rpi5_cortex_a76",
            "abi": "byte_reduce",
            "function_name": "block16_half_swap_sad",
            "summary": "Within each complete 16-byte block, accumulate `|inp[base + j] - inp[base + (j ^ 8)]|` for `j = 0..15`; for trailing `n % 16` bytes, accumulate `inp[i]`.",
            "baseline_code": r"""
uint64_t block16_half_swap_sad(const uint8_t *inp, size_t n) {
    uint64_t acc = 0;
    size_t full = (n / 16u) * 16u;
    for (size_t i = 0; i < full; ++i) {
        uint8_t a = inp[i];
        uint8_t b = inp[i ^ 8u];
        acc += (uint64_t)(a > b ? (a - b) : (b - a));
    }
    for (size_t i = full; i < n; ++i) {
        acc += (uint64_t)inp[i];
    }
    return acc;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

uint64_t block16_half_swap_sad(const uint8_t *inp, size_t n) {
    uint64_t acc = 0;
    size_t full = n & ~(size_t)15u;
    size_t i = 0;
#if defined(__aarch64__)
    uint32x4_t vsum = vdupq_n_u32(0);
    for (; i < full; i += 16) {
        uint8x16_t v = vld1q_u8(inp + i);
        uint8x16_t sw = vextq_u8(v, v, 8);
        uint8x16_t d = vabdq_u8(v, sw);
        vsum = vpadalq_u16(vsum, vpaddlq_u8(d));
    }
    acc += (uint64_t)vaddvq_u32(vsum);
#else
    for (; i < full; i += 16) {
        for (size_t j = 0; j < 8; ++j) {
            int32_t d = (int32_t)inp[i + j] - (int32_t)inp[i + j + 8];
            uint32_t m = (uint32_t)(d >> 31);
            acc += (uint64_t)((((uint32_t)d ^ m) - m) << 1);
        }
    }
#endif
    for (size_t t = full; t < n; ++t) {
        acc += (uint64_t)inp[t];
    }
    return acc;
}
""",
        },
        # --- Regime 3: ESP32-C3 / ESP32-C6 (`esp32c3`, RV32IMC Zero-FPU MCU, Q15.16 / Reciprocal / Small LUT) ---
        {
            "task_id": "emb_esp32_07_q16_tone_curve",
            "target": "esp32c3",
            "regime": "esp32c3_rv32imc",
            "abi": "byte_reduce",
            "function_name": "sensor_quad_tone_q16_sum",
            "summary": "Sum integer quadratic sensor tone curve `((x * x * 195u + x * 15615u) >> 16)` over `x = inp[i]` for `i = 0..n-1` on zero-FPU RV32IMC.",
            "baseline_code": r"""
uint64_t sensor_quad_tone_q16_sum(const uint8_t *inp, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = inp[i];
        uint32_t sq = 0;
        for (uint32_t k = 0; k < x; ++k) sq += x;
        uint32_t num = sq * 195u + x * 15615u;
        acc += (uint64_t)(num >> 16);
    }
    return acc;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

uint64_t sensor_quad_tone_q16_sum(const uint8_t *inp, size_t n) {
#if defined(__riscv) || defined(__XTENSA__) || defined(__arm__)
    static uint8_t lut[256];
    static int ready = 0;
    if (!ready) {
        for (uint32_t x = 0; x < 256u; ++x) {
            lut[x] = (uint8_t)((x * x * 195u + x * 15615u) >> 16);
        }
        ready = 1;
    }
    uint64_t total = 0;
    uint32_t local = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        local += (uint32_t)lut[inp[i]] + (uint32_t)lut[inp[i + 1]]
               + (uint32_t)lut[inp[i + 2]] + (uint32_t)lut[inp[i + 3]];
        if ((i & 4092u) == 4092u) {
            total += (uint64_t)local;
            local = 0;
        }
    }
    for (; i < n; ++i) local += (uint32_t)lut[inp[i]];
    return total + (uint64_t)local;
#else
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = inp[i];
        acc += (uint64_t)((x * x * 195u + x * 15615u) >> 16);
    }
    return acc;
#endif
}
""",
        },
        {
            "task_id": "emb_esp32_08_bcd_pack_div10",
            "target": "esp32c3",
            "regime": "esp32c3_rv32imc",
            "abi": "byte_transform",
            "function_name": "clamp99_to_bcd_u8",
            "summary": "Clamp each byte `v = inp[i] > 99 ? 99 : inp[i]` and write packed decimal BCD `((v / 10) << 4) | (v % 10)` to `out[i]`, returning `n`.",
            "baseline_code": r"""
size_t clamp99_to_bcd_u8(const uint8_t *inp, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = inp[i];
        if (v > 99u) v = 99u;
        uint32_t q = 0;
        while (v >= 10u) {
            v -= 10u;
            ++q;
        }
        out[i] = (uint8_t)((q << 4) | v);
    }
    return n;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

size_t clamp99_to_bcd_u8(const uint8_t *inp, size_t n, uint8_t *out) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint8x16_t c99 = vdupq_n_u8(99);
    const uint8x8_t m205 = vdup_n_u8(205);
    const uint8x16_t c10 = vdupq_n_u8(10);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vminq_u8(vld1q_u8(inp + i), c99);
        uint16x8_t q_lo = vshrq_n_u16(vmull_u8(vget_low_u8(v), m205), 11);
        uint16x8_t q_hi = vshrq_n_u16(vmull_u8(vget_high_u8(v), m205), 11);
        uint8x16_t q = vcombine_u8(vmovn_u16(q_lo), vmovn_u16(q_hi));
        uint8x16_t r = vmlsq_u8(v, q, c10);
        vst1q_u8(out + i, vorrq_u8(vshlq_n_u8(q, 4), r));
    }
#endif
    for (; i < n; ++i) {
        uint32_t v = inp[i];
        if (v > 99u) v = 99u;
        uint32_t q = (v * 205u) >> 11;
        uint32_t r = v - q * 10u;
        out[i] = (uint8_t)((q << 4) | r);
    }
    return n;
}
""",
        },
        {
            "task_id": "emb_esp32_09_poly_crc8_stream",
            "target": "esp32c3",
            "regime": "esp32c3_rv32imc",
            "abi": "byte_reduce",
            "function_name": "reflected_crc8_8c_stream",
            "summary": "Compute reflected 8-bit checksum (polynomial `0x8Cu`, initial state `0x00u`) sequentially across `inp[0..n)` and return the final 8-bit state.",
            "baseline_code": r"""
uint64_t reflected_crc8_8c_stream(const uint8_t *inp, size_t n) {
    uint8_t crc = 0u;
    for (size_t i = 0; i < n; ++i) {
        crc ^= inp[i];
        for (int b = 0; b < 8; ++b) {
            if ((crc & 1u) != 0u) crc = (uint8_t)((crc >> 1) ^ 0x8Cu);
            else crc = (uint8_t)(crc >> 1);
        }
    }
    return (uint64_t)crc;
}
""",
            "reference_champion_code": r"""
uint64_t reflected_crc8_8c_stream(const uint8_t *inp, size_t n) {
    static uint8_t table[256];
    static int init_done = 0;
    if (!init_done) {
        for (uint32_t v = 0; v < 256u; ++v) {
            uint8_t c = (uint8_t)v;
            for (int b = 0; b < 8; ++b) {
                c = (uint8_t)((c >> 1) ^ ((c & 1u) ? 0x8Cu : 0u));
            }
            table[v] = c;
        }
        init_done = 1;
    }
    uint8_t crc = 0u;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        crc = table[crc ^ inp[i]];
        crc = table[crc ^ inp[i + 1]];
        crc = table[crc ^ inp[i + 2]];
        crc = table[crc ^ inp[i + 3]];
    }
    for (; i < n; ++i) {
        crc = table[crc ^ inp[i]];
    }
    return (uint64_t)crc;
}
""",
        },
        # --- Regime 4: Compact 32-Bit SWAR / Tile Indexing (`esp32c3` + modern host non-regression) ---
        {
            "task_id": "emb_swar_10_ascii_upper",
            "target": "esp32c3",
            "regime": "swar_32bit_demoscene",
            "abi": "byte_transform",
            "function_name": "ascii_upper_copy_u8",
            "summary": "Copy `inp[0..n)` to `out[0..n)` converting lowercase ASCII `'a'..'z'` (`97..122`) to uppercase `'A'..'Z'` (`65..90`), leaving all other bytes unchanged. Return `n`.",
            "baseline_code": r"""
size_t ascii_upper_copy_u8(const uint8_t *inp, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = inp[i];
        if (c >= (uint8_t)'a' && c <= (uint8_t)'z') {
            c = (uint8_t)(c - 32u);
        }
        out[i] = c;
    }
    return n;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

size_t ascii_upper_copy_u8(const uint8_t *inp, size_t n, uint8_t *out) {
#if defined(__aarch64__)
    size_t i = 0;
    const uint8x16_t ca = vdupq_n_u8((uint8_t)'a');
    const uint8x16_t c25 = vdupq_n_u8(25u);
    const uint8x16_t bit5 = vdupq_n_u8(32u);
    for (; i + 64 <= n; i += 64) {
        uint8x16_t v0 = vld1q_u8(inp + i);
        uint8x16_t v1 = vld1q_u8(inp + i + 16);
        uint8x16_t v2 = vld1q_u8(inp + i + 32);
        uint8x16_t v3 = vld1q_u8(inp + i + 48);
        vst1q_u8(out + i, vsubq_u8(v0, vandq_u8(vcleq_u8(vsubq_u8(v0, ca), c25), bit5)));
        vst1q_u8(out + i + 16, vsubq_u8(v1, vandq_u8(vcleq_u8(vsubq_u8(v1, ca), c25), bit5)));
        vst1q_u8(out + i + 32, vsubq_u8(v2, vandq_u8(vcleq_u8(vsubq_u8(v2, ca), c25), bit5)));
        vst1q_u8(out + i + 48, vsubq_u8(v3, vandq_u8(vcleq_u8(vsubq_u8(v3, ca), c25), bit5)));
    }
    for (; i < n; ++i) {
        uint8_t c = inp[i];
        if ((uint8_t)(c - (uint8_t)'a') <= 25u) c = (uint8_t)(c - 32u);
        out[i] = c;
    }
    return n;
#elif defined(__riscv) || defined(__XTENSA__)
    size_t i = 0;
    while (i < n && (((uintptr_t)(out + i)) & 3u) != 0u) {
        uint8_t c = inp[i];
        if ((uint8_t)(c - (uint8_t)'a') <= 25u) c = (uint8_t)(c - 32u);
        out[i++] = c;
    }
    const uintptr_t in_mis = ((uintptr_t)(inp + i)) & 3u;
    if (in_mis == 0u) {
        for (; i + 4 <= n; i += 4) {
            uint32_t w = *(const uint32_t *)(inp + i);
            uint32_t lo = w & 0x7F7F7F7Fu;
            uint32_t ge_a = lo + 0x1F1F1F1Fu;
            uint32_t le_z = 0xFAFAFAFAu - lo;
            uint32_t mask = ((ge_a & le_z & (~w & 0x80808080u)) >> 2) & 0x20202020u;
            *(uint32_t *)(out + i) = w - mask;
        }
    } else if (i + 8 <= n) {
        const uint32_t rsh = (uint32_t)(in_mis * 8u);
        const uint32_t lsh = 32u - rsh;
        const uint32_t *ap = (const uint32_t *)((uintptr_t)(inp + i) & ~(uintptr_t)3u);
        uint32_t prev = *ap++;
        for (; i + 8 <= n; i += 4) {
            uint32_t next = *ap++;
            uint32_t w = (prev >> rsh) | (next << lsh);
            prev = next;
            uint32_t lo = w & 0x7F7F7F7Fu;
            uint32_t ge_a = lo + 0x1F1F1F1Fu;
            uint32_t le_z = 0xFAFAFAFAu - lo;
            uint32_t mask = ((ge_a & le_z & (~w & 0x80808080u)) >> 2) & 0x20202020u;
            *(uint32_t *)(out + i) = w - mask;
        }
    }
    for (; i < n; ++i) {
        uint8_t c = inp[i];
        if ((uint8_t)(c - (uint8_t)'a') <= 25u) c = (uint8_t)(c - 32u);
        out[i] = c;
    }
    return n;
#else
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = inp[i];
        if (c >= (uint8_t)'a' && c <= (uint8_t)'z') {
            c = (uint8_t)(c - 32u);
        }
        out[i] = c;
    }
    return n;
#endif
}
""",
        },
        {
            "task_id": "emb_swar_11_morton2d_tile",
            "target": "esp32c3",
            "regime": "swar_32bit_demoscene",
            "abi": "byte_reduce",
            "function_name": "morton2d_nibble_code_sum",
            "summary": "For each byte `b`, split `x = b & 15` and `y = b >> 4`, interleave bits into 8-bit 2D Morton Z-order index (`x` in even bits `0,2,4,6`, `y` in odd bits `1,3,5,7`), and return the sum across `inp[0..n)`.",
            "baseline_code": r"""
uint64_t morton2d_nibble_code_sum(const uint8_t *inp, size_t n) {
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = inp[i] & 15u;
        uint32_t y = (inp[i] >> 4) & 15u;
        uint32_t code = 0;
        for (int bit = 0; bit < 4; ++bit) {
            code |= ((x >> bit) & 1u) << (2 * bit);
            code |= ((y >> bit) & 1u) << (2 * bit + 1);
        }
        sum += (uint64_t)code;
    }
    return sum;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

uint64_t morton2d_nibble_code_sum(const uint8_t *inp, size_t n) {
    static const uint8_t spread16[16] = {
        0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15,
        0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55
    };
    uint64_t sum = 0;
    size_t i = 0;
#if defined(__aarch64__)
    const uint8x16_t tbl = vld1q_u8(spread16);
    const uint8x16_t m0f = vdupq_n_u8(15u);
    uint32x4_t acc = vdupq_n_u32(0);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(inp + i);
        uint8x16_t ex = vqtbl1q_u8(tbl, vandq_u8(v, m0f));
        uint8x16_t ey = vshlq_n_u8(vqtbl1q_u8(tbl, vshrq_n_u8(v, 4)), 1);
        acc = vpadalq_u16(acc, vpaddlq_u8(vorrq_u8(ex, ey)));
    }
    sum += (uint64_t)vaddvq_u32(acc);
#else
    while (i < n && (((uintptr_t)(inp + i)) & 3u) != 0u) {
        uint32_t b = inp[i++];
        sum += (uint64_t)((uint32_t)spread16[b & 15u] | ((uint32_t)spread16[b >> 4] << 1));
    }
    uint32_t local = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t w = *(const uint32_t *)(inp + i);
        uint32_t x = w & 0x0F0F0F0Fu;
        uint32_t y = (w >> 4) & 0x0F0F0F0Fu;
        x = (x | (x << 2)) & 0x33333333u;
        x = (x | (x << 1)) & 0x55555555u;
        y = (y | (y << 2)) & 0x33333333u;
        y = (y | (y << 1)) & 0x55555555u;
        uint32_t m = x | (y << 1);
        uint32_t pair = (m & 0x00FF00FFu) + ((m >> 8) & 0x00FF00FFu);
        local += (pair + (pair >> 16)) & 0xFFFFu;
        if ((i & 4092u) == 4092u) {
            sum += (uint64_t)local;
            local = 0;
        }
    }
    sum += (uint64_t)local;
#endif
    for (; i < n; ++i) {
        uint32_t b = inp[i];
        sum += (uint64_t)((uint32_t)spread16[b & 15u] | ((uint32_t)spread16[b >> 4] << 1));
    }
    return sum;
}
""",
        },
        {
            "task_id": "emb_swar_12_sparse_zero_sign",
            "target": "esp32c3",
            "regime": "swar_32bit_demoscene",
            "abi": "byte_reduce",
            "function_name": "count_zero_plus_2x_highbit",
            "summary": "Across `inp[0..n)`, count `(inp[i] == 0 ? 1 : 0) + ((inp[i] & 128) ? 2 : 0)` and return the total sum.",
            "baseline_code": r"""
uint64_t count_zero_plus_2x_highbit(const uint8_t *inp, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = inp[i];
        if (b == 0u) acc += 1ULL;
        if ((b & 128u) != 0u) acc += 2ULL;
    }
    return acc;
}
""",
            "reference_champion_code": r"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

uint64_t count_zero_plus_2x_highbit(const uint8_t *inp, size_t n) {
    uint64_t acc = 0;
    size_t i = 0;
#if defined(__aarch64__)
    const uint8x16_t z = vdupq_n_u8(0);
    uint32x4_t vsum = vdupq_n_u32(0);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(inp + i);
        uint8x16_t is_z = vshrq_n_u8(vceqq_u8(v, z), 7);
        uint8x16_t hi2 = vshlq_n_u8(vshrq_n_u8(v, 7), 1);
        vsum = vpadalq_u16(vsum, vpaddlq_u8(vaddq_u8(is_z, hi2)));
    }
    acc += (uint64_t)vaddvq_u32(vsum);
#else
    while (i < n && (((uintptr_t)(inp + i)) & 3u) != 0u) {
        uint32_t b = inp[i++];
        acc += (uint64_t)((b == 0u ? 1u : 0u) + ((b >> 7) << 1));
    }
    uint32_t z_cnt = 0;
    uint32_t h_cnt = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t w = *(const uint32_t *)(inp + i);
        uint32_t nz_hi = (((w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | w) | 0x7F7F7F7Fu;
        uint32_t z_bits = (~nz_hi >> 7) & 0x01010101u;
        uint32_t h_bits = (w >> 7) & 0x01010101u;
        z_cnt += (z_bits * 0x01010101u) >> 24;
        h_cnt += (h_bits * 0x01010101u) >> 24;
        if ((i & 8188u) == 8188u) {
            acc += (uint64_t)z_cnt + ((uint64_t)h_cnt << 1);
            z_cnt = 0;
            h_cnt = 0;
        }
    }
    acc += (uint64_t)z_cnt + ((uint64_t)h_cnt << 1);
#endif
    for (; i < n; ++i) {
        uint32_t b = inp[i];
        acc += (uint64_t)((b == 0u ? 1u : 0u) + ((b >> 7) << 1));
    }
    return acc;
}
""",
        },
    ]

    out: list[dict[str, Any]] = []
    for sp in raw_specs:
        out.append(
            {
                **sp,
                "lang": "c11",
                "min_speedup_x": 1.20,
                "system_prompt": SYSTEM_PROMPT_EMBEDDED,
                "user_prompt": _make_prompt(
                    sp["function_name"], sp["target"], sp["abi"], sp["summary"], sp["baseline_code"]
                ),
            }
        )
    return out


def build_36_decontaminated_booster_rows() -> list[dict[str, Any]]:
    """Create 36 distinct additive cross-hardware training problems (completely separate from all 12 holdout tasks)
    and verify every single target solution in QEMU + `llvm-mca` + modern host ABBA."""
    families = [
        # Family A: Weighted nibble linear combinations on ESP32-C3 + AArch64 NEON
        *[
            {
                "id": f"emb_boost_nib_{idx:02d}",
                "target": "esp32c3",
                "abi": "byte_reduce",
                "fn": f"weighted_nibble_mix_{ca}_{cb}",
                "summary": f"Accumulate `{ca} * (b & 15) + {cb} * (b >> 4)` across `inp[0..n)`.",
                "base": f"""
uint64_t weighted_nibble_mix_{ca}_{cb}(const uint8_t *src_bytes, size_t byte_cnt) {{
    uint64_t accum_val = 0;
    size_t cursor = 0;
    while (cursor < byte_cnt) {{
        uint32_t raw_sample = src_bytes[cursor];
        uint32_t low_nib = raw_sample & 15u;
        uint32_t high_nib = raw_sample >> 4;
        uint32_t term = 0;
        for (uint32_t rep_a = 0; rep_a < {ca}u; rep_a++) term += low_nib;
        for (uint32_t rep_b = 0; rep_b < {cb}u; rep_b++) term += high_nib;
        accum_val += (uint64_t)term;
        cursor++;
    }}
    return accum_val;
}}
""",
                "bad_unguarded": f"""
uint64_t weighted_nibble_mix_{ca}_{cb}(const uint8_t *src_bytes, size_t byte_cnt) {{
    uint64_t accum_val = 0;
    for (size_t cursor = 0; cursor < byte_cnt; cursor++) {{
        float fp_val = (float)(src_bytes[cursor] & 15u) * {ca}.0f + (float)(src_bytes[cursor] >> 4) * {cb}.0f;
        accum_val += (uint64_t)(uint32_t)fp_val;
    }}
    return accum_val;
}}
""",
                "champ": f"""
uint64_t weighted_nibble_mix_{ca}_{cb}(const uint8_t *src_bytes, size_t byte_cnt) {{
#if defined(__riscv) || defined(__XTENSA__) || defined(__arm__)
    uint64_t grand_total = 0;
    size_t cursor = 0;
    while (cursor < byte_cnt && (((uintptr_t)(src_bytes + cursor)) & 3u) != 0u) {{
        uint32_t oct = src_bytes[cursor++];
        grand_total += (uint64_t)((oct & 15u) * {ca}u + (oct >> 4) * {cb}u);
    }}
    uint32_t sum_low = 0, sum_high = 0;
    while (cursor + 4 <= byte_cnt) {{
        uint32_t pack4 = *(const uint32_t *)(src_bytes + cursor);
        uint32_t nib_lo = pack4 & 0x0F0F0F0Fu;
        uint32_t nib_hi = (pack4 >> 4) & 0x0F0F0F0Fu;
        sum_low += (nib_lo * 0x01010101u) >> 24;
        sum_high += (nib_hi * 0x01010101u) >> 24;
        if ((cursor & 8188u) == 8188u) {{
            grand_total += (uint64_t)sum_low * {ca}ULL + (uint64_t)sum_high * {cb}ULL;
            sum_low = 0; sum_high = 0;
        }}
        cursor += 4;
    }}
    grand_total += (uint64_t)sum_low * {ca}ULL + (uint64_t)sum_high * {cb}ULL;
    while (cursor < byte_cnt) {{
        uint32_t oct = src_bytes[cursor++];
        grand_total += (uint64_t)((oct & 15u) * {ca}u + (oct >> 4) * {cb}u);
    }}
    return grand_total;
#else
    uint64_t grand_total = 0;
    for (size_t cursor = 0; cursor < byte_cnt; cursor++) {{
        uint32_t oct = src_bytes[cursor];
        grand_total += (uint64_t)((oct & 15u) * {ca}u + (oct >> 4) * {cb}u);
    }}
    return grand_total;
#endif
}}
""",
                "thought": (
                    "1. Target is zero-FPU `esp32c3` (`RV32IMC`) with modern 64-bit host non-regression required.\n"
                    "2. Guard the 32-bit SWAR nibble accumulator (`0x0F0F0F0Fu`, `* 0x01010101u >> 24`, deferred weight multiply) "
                    "under `#if defined(__riscv) || defined(__XTENSA__) || defined(__arm__)`, while keeping a clean closed-form `#else` "
                    "path that Clang `-O3` autovectorizes into 4x-unrolled 64-byte/iter NEON/AVX2 with zero regression on modern 64-bit CPUs."
                ),
            }
            for idx, (ca, cb) in enumerate([(3, 5), (7, 2), (5, 9), (4, 11), (6, 7), (9, 3)], start=1)
        ],
        # Family B: In-order Cortex-A53 (`rpi3`) 4-way unrolled NEON `vcntq_u8` bit-density byte transforms
        *[
            {
                "id": f"emb_boost_a53_{idx:02d}",
                "target": "rpi3",
                "abi": "byte_transform",
                "fn": f"bitcount_affine_map_{gain}_{bias}",
                "summary": f"For each byte `b = inp[i]`, compute `c = popcount(b)` and write `(uint8_t)(c * {gain}u + {bias}u)` to `out[i]`, returning `n`.",
                "base": f"""
size_t bitcount_affine_map_{gain}_{bias}(const uint8_t *samples, size_t sample_len, uint8_t *dst_buf) {{
    size_t pos = 0;
    while (pos < sample_len) {{
        uint32_t bits = samples[pos];
        uint32_t ones = 0;
        while (bits != 0u) {{
            bits &= (bits - 1u);
            ones++;
        }}
        dst_buf[pos] = (uint8_t)(ones * {gain}u + {bias}u);
        pos++;
    }}
    return sample_len;
}}
""",
                "bad_unguarded": None,
                "champ": f"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

size_t bitcount_affine_map_{gain}_{bias}(const uint8_t *samples, size_t sample_len, uint8_t *dst_buf) {{
    size_t pos = 0;
#if defined(__aarch64__)
    const uint8x16_t v_gain = vdupq_n_u8({gain}u);
    const uint8x16_t v_bias = vdupq_n_u8({bias}u);
    while (pos + 64 <= sample_len) {{
        uint8x16_t cnt0 = vcntq_u8(vld1q_u8(samples + pos));
        uint8x16_t cnt1 = vcntq_u8(vld1q_u8(samples + pos + 16));
        uint8x16_t cnt2 = vcntq_u8(vld1q_u8(samples + pos + 32));
        uint8x16_t cnt3 = vcntq_u8(vld1q_u8(samples + pos + 48));
        vst1q_u8(dst_buf + pos,      vmlaq_u8(v_bias, cnt0, v_gain));
        vst1q_u8(dst_buf + pos + 16, vmlaq_u8(v_bias, cnt1, v_gain));
        vst1q_u8(dst_buf + pos + 32, vmlaq_u8(v_bias, cnt2, v_gain));
        vst1q_u8(dst_buf + pos + 48, vmlaq_u8(v_bias, cnt3, v_gain));
        pos += 64;
    }}
#endif
    while (pos < sample_len) {{
        uint32_t ones = (uint32_t)__builtin_popcount((uint32_t)samples[pos]);
        dst_buf[pos] = (uint8_t)(ones * {gain}u + {bias}u);
        pos++;
    }}
    return sample_len;
}}
""",
                "thought": (
                    "1. Brian Kernighan's `while (x &= x - 1)` loop causes data-dependent branch mispredictions on in-order `arm_cortex_a53` (`rpi3`) and blocks Clang autovectorization.\n"
                    "2. Unroll 4 independent NEON vectors (`64 bytes/iter`) using `vcntq_u8` + `vmlaq_u8` under `#if defined(__aarch64__)` with a `__builtin_popcount` scalar tail."
                ),
            }
            for idx, (gain, bias) in enumerate([(7, 12), (9, 5), (11, 16), (13, 8), (15, 20), (17, 4)], start=1)
        ],
        # Family C: Cortex-A76 (`rpi5`) register-resident 16-entry `vqtbl1q_u8` nibble LUT reductions
        *[
            {
                "id": f"emb_boost_a76_{idx:02d}",
                "target": "rpi5",
                "abi": "byte_reduce",
                "fn": f"nibble_sbox_energy_{k_mul}",
                "summary": f"Sum `sbox[inp[i] & 15] + {k_mul}u * sbox[inp[i] >> 4]` across `inp[0..n)` where `sbox[j] = ((j * 13u + 5u) & 15u)`.",
                "base": f"""
uint64_t nibble_sbox_energy_{k_mul}(const uint8_t *frame_ptr, size_t frame_bytes) {{
    static const uint8_t perm16[16] = {{5, 2, 15, 12, 9, 6, 3, 0, 13, 10, 7, 4, 1, 14, 11, 8}};
    uint64_t energy = 0;
    size_t idx = 0;
    while (idx < frame_bytes) {{
        uint32_t raw_b = frame_ptr[idx];
        uint32_t sub_lo = perm16[raw_b & 15u];
        uint32_t sub_hi = perm16[raw_b >> 4];
        energy += (uint64_t)(sub_lo + {k_mul}u * sub_hi);
        idx++;
    }}
    return energy;
}}
""",
                "bad_unguarded": None,
                "champ": f"""
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

uint64_t nibble_sbox_energy_{k_mul}(const uint8_t *frame_ptr, size_t frame_bytes) {{
    static const uint8_t perm16[16] = {{5, 2, 15, 12, 9, 6, 3, 0, 13, 10, 7, 4, 1, 14, 11, 8}};
    uint64_t energy = 0;
    size_t idx = 0;
#if defined(__aarch64__)
    const uint8x16_t perm_reg = vld1q_u8(perm16);
    const uint8x16_t nib_mask = vdupq_n_u8(15u);
    const uint8x16_t scale_reg = vdupq_n_u8({k_mul}u);
    uint32x4_t lane_a = vdupq_n_u32(0);
    uint32x4_t lane_b = vdupq_n_u32(0);
    while (idx + 32 <= frame_bytes) {{
        uint8x16_t blk_a = vld1q_u8(frame_ptr + idx);
        uint8x16_t blk_b = vld1q_u8(frame_ptr + idx + 16);
        uint8x16_t val_a = vmlaq_u8(vqtbl1q_u8(perm_reg, vandq_u8(blk_a, nib_mask)), vqtbl1q_u8(perm_reg, vshrq_n_u8(blk_a, 4)), scale_reg);
        uint8x16_t val_b = vmlaq_u8(vqtbl1q_u8(perm_reg, vandq_u8(blk_b, nib_mask)), vqtbl1q_u8(perm_reg, vshrq_n_u8(blk_b, 4)), scale_reg);
        lane_a = vpadalq_u16(lane_a, vpaddlq_u8(val_a));
        lane_b = vpadalq_u16(lane_b, vpaddlq_u8(val_b));
        idx += 32;
    }}
    energy += (uint64_t)vaddvq_u32(vaddq_u32(lane_a, lane_b));
#endif
    while (idx < frame_bytes) {{
        uint32_t raw_b = frame_ptr[idx];
        energy += (uint64_t)((uint32_t)perm16[raw_b & 15u] + {k_mul}u * (uint32_t)perm16[raw_b >> 4]);
        idx++;
    }}
    return energy;
}}
""",
                "thought": (
                    "1. Scalar `sbox[16]` table indexing cannot be autovectorized into SIMD gathers on ARMv8.\n"
                    "2. Load `sbox` once into a NEON register and execute 16-lane parallel table lookups via `vqtbl1q_u8` + `vmlaq_u8` across dual accumulators (`s0`, `s1`)."
                ),
            }
            for idx, k_mul in enumerate([2, 3, 4, 5, 6, 7], start=1)
        ],
        # Family D: ESP32-C3 Reciprocal division & Q15.16 integer DSP without FPU traps
        *[
            {
                "id": f"emb_boost_q16_{idx:02d}",
                "target": "esp32c3",
                "abi": "byte_transform",
                "fn": f"div_const_quant_{div_k}",
                "summary": f"Write integer quotient `inp[i] / {div_k}u` to `out[0..n)` without runtime hardware division loops on RV32IMC, returning `n`.",
                "base": f"""
size_t div_const_quant_{div_k}(const uint8_t *raw_in, size_t num_elems, uint8_t *quant_out) {{
    size_t step = 0;
    while (step < num_elems) {{
        uint32_t rem = raw_in[step];
        uint32_t quot = 0;
        while (rem >= {div_k}u) {{
            rem -= {div_k}u;
            quot++;
        }}
        quant_out[step] = (uint8_t)quot;
        step++;
    }}
    return num_elems;
}}
""",
                "bad_unguarded": f"""
size_t div_const_quant_{div_k}(const uint8_t *raw_in, size_t num_elems, uint8_t *quant_out) {{
    size_t aligned4 = num_elems & ~(size_t)3u;
    for (size_t step = 0; step < aligned4; step++) {{
        quant_out[step] = (uint8_t)(((uint32_t)raw_in[step] * {mul_k}u) >> {sh_k});
    }}
    return num_elems;
}}
""",
                "champ": f"""
size_t div_const_quant_{div_k}(const uint8_t *raw_in, size_t num_elems, uint8_t *quant_out) {{
#if defined(__riscv) || defined(__XTENSA__) || defined(__arm__)
    size_t step = 0;
    while (step + 4 <= num_elems) {{
        quant_out[step]     = (uint8_t)(((uint32_t)raw_in[step]     * {mul_k}u) >> {sh_k});
        quant_out[step + 1] = (uint8_t)(((uint32_t)raw_in[step + 1] * {mul_k}u) >> {sh_k});
        quant_out[step + 2] = (uint8_t)(((uint32_t)raw_in[step + 2] * {mul_k}u) >> {sh_k});
        quant_out[step + 3] = (uint8_t)(((uint32_t)raw_in[step + 3] * {mul_k}u) >> {sh_k});
        step += 4;
    }}
    while (step < num_elems) {{
        quant_out[step] = (uint8_t)(((uint32_t)raw_in[step] * {mul_k}u) >> {sh_k});
        step++;
    }}
    return num_elems;
#else
    for (size_t step = 0; step < num_elems; step++) {{
        quant_out[step] = (uint8_t)(raw_in[step] / {div_k}u);
    }}
    return num_elems;
#endif
}}
""",
                "thought": (
                    f"1. Exact unsigned reciprocal for `v in 0..255` divided by `{div_k}` is `(v * {mul_k}u) >> {sh_k}` (zero FPU, zero division loops).\n"
                    "2. Unroll 4x under `#if defined(__riscv) || defined(__XTENSA__) || defined(__arm__)` for single-issue RV32IMC while keeping "
                    "a clean autovectorizable `#else` loop so modern 64-bit CPUs unroll 64 bytes/iter at full NEON/AVX2 throughput."
                ),
            }
            for idx, (div_k, mul_k, sh_k) in enumerate(
                [(3, 171, 9), (5, 205, 10), (6, 171, 10), (7, 2341, 14), (9, 456, 12), (11, 745, 13)], start=1
            )
        ],
    ]

    rows: list[dict[str, Any]] = []
    for fam in families:
        sc = emulate_embedded_candidate(
            fam["base"],
            fam["champ"],
            function_name=fam["fn"],
            target=fam["target"],
            abi=fam["abi"],
            verify_modern_host=True,
            min_mca_speedup=1.20,
        )
        if not sc.get("verified_fast"):
            raise RuntimeError(f"Booster candidate {fam['id']} failed QEMU/MCA/Host verification: {sc}")

        uprompt = _make_prompt(fam["fn"], fam["target"], fam["abi"], fam["summary"], fam["base"])
        ans = f"<think>\n{fam['thought']}\n</think>\n```c\n{fam['champ'].strip()}\n```"
        rows.append(
            {
                "id": fam["id"],
                "domain": "cpu_xray_embedded_additive",
                "target": fam["target"],
                "verified_speedup_x": sc["speedup_x"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_EMBEDDED},
                    {"role": "user", "content": uprompt},
                    {"role": "assistant", "content": ans},
                ],
            }
        )

        # Emit 12 Turn-2 diagnostic repair rows (6 soft-float trap repairs + 6 prime-tail repairs)
        if fam.get("bad_unguarded") is not None:
            bad_sc = emulate_embedded_candidate(
                fam["base"],
                fam["bad_unguarded"],
                function_name=fam["fn"],
                target=fam["target"],
                abi=fam["abi"],
                verify_modern_host=True,
                min_mca_speedup=1.20,
            )
            if bad_sc.get("verified_fast"):
                raise RuntimeError(f"Expected bad draft for {fam['id']} to fail verification!")
            repair_msg = (
                f"Your Turn-1 candidate for `{fam['fn']}` on `{fam['target']}` failed `cpu-xray embedded emulate`:\n"
                f"- status: `{bad_sc.get('status')}`\n"
                f"- compile_ok: `{bad_sc.get('compile_ok')}`\n"
                f"- qemu_80x_canaries_passed: `{bad_sc.get('correct')}`\n"
                f"- budget_ok: `{bad_sc.get('budget_ok')}`\n"
                f"- diagnostic: `{bad_sc.get('error')}`\n"
                "Fix all soft-float / tail / modern-host non-regression issues and emit ONE corrected ```c fenced block."
            )
            rows.append(
                {
                    "id": f"{fam['id']}_turn2_repair",
                    "domain": "cpu_xray_embedded_additive_repair",
                    "target": fam["target"],
                    "verified_speedup_x": sc["speedup_x"],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_EMBEDDED},
                        {"role": "user", "content": uprompt},
                        {
                            "role": "assistant",
                            "supervise": False,
                            "content": f"<think>\nDraft attempt.\n</think>\n```c\n{fam['bad_unguarded'].strip()}\n```",
                        },
                        {"role": "user", "content": repair_msg},
                        {"role": "assistant", "content": ans},
                    ],
                }
            )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH)
    args = ap.parse_args()

    bench_dir = REPO_ROOT / "benchmarks/holdout_cpu_xray_embedded_12"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "DO_NOT_TRAIN_HOLDOUT.json").write_text(
        json.dumps(
            {
                "do_not_train": True,
                "suite": "holdout_cpu_xray_embedded_12",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "tasks": 12,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    holdout_tasks = build_12_holdout_tasks()
    bench_p = bench_dir / "holdout_cpu_xray_embedded_12.jsonl"
    bench_p.write_text("".join(json.dumps(t) + "\n" for t in holdout_tasks), encoding="utf-8")

    # 1. Verify all 12 holdout champions pass bare-metal QEMU + `llvm-mca` + modern-host ABBA!
    holdout_results = []
    for t in holdout_tasks:
        sc = emulate_embedded_candidate(
            t["baseline_code"],
            t["reference_champion_code"],
            function_name=t["function_name"],
            target=t["target"],
            abi=t["abi"],
            verify_modern_host=True,
            min_mca_speedup=float(t["min_speedup_x"]),
        )
        if not sc.get("verified_fast"):
            raise RuntimeError(f"Holdout champion {t['task_id']} failed verification: {sc}")
        holdout_results.append(
            {
                "task_id": t["task_id"],
                "target": t["target"],
                "speedup_x": sc["speedup_x"],
                "host_wall_speedup_x": (sc.get("modern_host") or {}).get("host_wall_speedup_x"),
            }
        )

    # 2. Build & QEMU/MCA/ABBA-verify 36 additive booster rows, then verify against ALL 8 protected suites (148 tasks)!
    booster_rows = build_36_decontaminated_booster_rows()
    out_dir = args.scratch_dir / "zero_regression_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    booster_p = out_dir / "embedded_cpu_xray_additive_booster_36.jsonl"
    suite_paths = get_all_7_protected_suite_paths(args.scratch_dir)
    fw = verify_zero_regression_training_corpus(
        booster_rows,
        suite_paths,
        min_protected_tasks=148,
        train_path_for_sentinel_check=booster_p,
    )
    booster_p.write_text("".join(json.dumps(r) + "\n" for r in booster_rows), encoding="utf-8")

    summary = {
        "ok": True,
        "holdout_jsonl": str(bench_p),
        "holdout_champions_verified": len(holdout_results),
        "holdout_results": holdout_results,
        "booster_jsonl": str(booster_p),
        "booster_rows_verified": len(booster_rows),
        "decontam_firewall": fw,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
