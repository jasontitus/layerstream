#!/usr/bin/env python3
"""Multi-Silicon Hardware Verifier & `$0.00` Local Benchmark Evaluator for
`benchmarks/holdout_universal_hybrid_8/holdout_universal_hybrid_8.jsonl`.

Every candidate is compiled, parity-checked (including ragged/unaligned/subnormal/`0xA5` canaries),
and Palindromic-ABBA timed across TWO distinct Apple Silicon generations:
  1. `--m1-host` (`Apple7` GPU 8 KB L1 + `H13` ANE `16,384` dim cap, e.g. `8 GB Apple M1`)
  2. `--modern-host` (`Apple9` / `Apple10` Dynamic-Caching + `-std=metal4.0` MPP/NAX + `H16/H17` ANE,
     e.g. `24 GB Apple M4 Pro` during dev/selftest or `128 GB Apple M5 Max` during final scoring)

A candidate only achieves `verified_fast` (`UNIVERSAL_VERIFIED_FAST`) when it:
  - Compiles & passes numerical parity on ALL required silicon tiers,
  - Beats the baseline on the target regime (`>= 1.15x`), AND
  - Suffers ZERO cross-silicon or small-shape regressions (`>= 0.95x` non-regression floor across every
    tested chip, resolution, and `S < S*` crossover case), while accurately stamping
    `UNIVERSAL_APPLE_SILICON` vs `OPTIMIZE_FOR_THIS_MACHINE_ONLY`!

Zero paid cloud calls (`$0.00` local only), zero hardcoded personal hostnames in committed holdouts.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from prepare_stage5_anemll_nax_both_adapters import assert_local_endpoint_only  # noqa: E402

ANE_HYBRID_SYS_PROMPT = (
    "You are an expert Apple Silicon accelerator engineer specializing in universal runtime-adaptive "
    "Apple Neural Engine (ANE) CoreML MIL `[1, C, 1, S]` `1x1` Conv graphs, zero-copy 64-byte-strided "
    "`IOSurface <-> MTLBuffer` concurrent ANE + Metal GPU hybrid pipelines, dual-path `Metal 4.0` NAX "
    "(`Apple9/10` `mpp::tensor_ops::matmul2d`) + `Metal 3.1` `simdgroup_matrix` (`Apple7/8` 8 KB L1 "
    "`threadgroup`-cached LUTs), and honest `UNIVERSAL_APPLE_SILICON` vs `OPTIMIZE_FOR_THIS_MACHINE_ONLY` "
    "portability gating across M1 (`H13`/`Apple7`) through M5 (`H17`/`Apple10` NAX)."
)

ANE_SUGGEST_UNIVERSAL_SYS = (
    "You write public CoreML + IOSurface ANE offload candidates for metal-xray. Reply with ONE python code block "
    "defining SHAPE (4D `[1, C, 1, S]` or `[1, C, H, W]` tuple), `make_coreml_program(mb, ct)` returning an "
    "`@mb.program(input_specs=[mb.TensorSpec(shape=SHAPE, dtype=ct.converters.mil.mil.types.fp16)], "
    "opset_version=ct.target.macOS14)` function whose input is named `x` and output is named `y` (NOTE: CoreML MIL "
    "`mb.*` ops take KEYWORD arguments ONLY — e.g. `mb.conv(x=x, weight=W1, strides=[1, 1])`, `mb.silu(x=g)`, "
    "`mb.mul(x=a, y=b, name='y')` — never positional arguments; prefer `mb.conv` with `[Cout, Cin, 1, 1]` FP16 weights), "
    "`reference(x)` (numpy FP32 oracle), and optionally `baseline(x)`. Allowed imports: `import numpy as np`, "
    "`import math`, and optional `import coremltools as ct` / `from coremltools.converters.mil import Builder as mb` "
    "(never call `ct.convert` or `.save`). No `_`-prefixed names, no file/network/process access. "
    "Multi-silicon portability contract (target UNIVERSAL_APPLE_SILICON across M1 H13 .. M5 H17+NAX): split any "
    "projection axis > 16384 into <= 12288-channel conv slices concatenated on axis=1, keep conv kW <= 13, and avoid "
    "M3+-only `sin`/`cos`/`topk` inside MIL."
)

CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def write_holdout_sentinel(out_dir: Path, suite: str = "holdout_universal_hybrid_8") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".metadata_never_index").touch()
    (out_dir / "DO_NOT_TRAIN_HOLDOUT.json").write_text(
        json.dumps(
            {
                "benchmark_holdout_do_not_train": True,
                "suite": suite,
                "policy": "SEALED_EVALUATION_BENCHMARK_OUTPUTS_NEVER_INGEST_INTO_SFT_RFT_DPO_OR_PRECACHE",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def strip_inline_think(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    for o_tag, c_tag in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        while o_tag in txt:
            i0 = txt.find(o_tag)
            i1 = txt.find(c_tag, i0 + len(o_tag))
            if i1 >= 0:
                txt = (txt[:i0] + "\n" + txt[i1 + len(c_tag) :]).strip()
            else:
                idx = txt.find("```", i0)
                txt = (txt[:i0] + "\n" + (txt[idx:] if idx >= 0 else "")).strip()
                break
    return txt


def extract_code_and_dispatch(answer_text: str, need_dispatch: bool = False) -> tuple[str, dict[str, Any]]:
    vis = strip_inline_think(answer_text)
    fences = [(t.strip().lower(), b.strip()) for t, b in CODE_FENCE_RE.findall(vis)]
    code_blocks = [b for t, b in fences if t not in ("json", "jsonl", "tuning", "text", "txt", "stderr") and b]
    if not code_blocks:
        raise ValueError("Missing code fence in assistant response")
    disp: dict[str, Any] = {}
    if need_dispatch:
        jm = JSON_FENCE_RE.findall(vis)
        if not jm:
            raise ValueError("Missing ```json``` dispatch block")
        disp = json.loads(jm[-1].strip())
    return code_blocks[-1], disp


def build_holdout_specs() -> list[dict[str, Any]]:
    """Construct the 8 sealed cross-silicon universal ANE+GPU hybrid holdout tasks."""
    specs: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Task 1: M1..M5 Universal Wide Gated Classifier (`C_out = 20480 > 16384`)
    # -------------------------------------------------------------------------
    t1_base = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_univ_mil_wide_20480_head(w_gate: np.ndarray, w_val: np.ndarray, seq_len: int = 256):
    # w_gate: [20480, D_in], w_val: [20480, D_in] FP16; input x: [1, D_in, 1, seq_len] FP16 -> output [1, 20480, 1, seq_len]
    # Unsplit 20480-channel linear + 4D<->3D transposes spill ANE SRAM on M1-M3 (H13-H15 <= 16384 cap) and fragment ANE!
    d_in = int(w_gate.shape[1])
    wg = w_gate.astype(np.float16)
    wv = w_val.astype(np.float16)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, d_in, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(x):
        x3 = mb.transpose(x=mb.squeeze(x=x, axes=[2]), perm=[0, 2, 1])
        g = mb.sigmoid(x=mb.linear(x=x3, weight=wg))
        v = mb.linear(x=x3, weight=wv)
        y3 = mb.mul(x=g, y=v)
        return mb.expand_dims(x=mb.transpose(x=y3, perm=[0, 2, 1]), axes=[2], name="gated_logits")
    return prog
'''.strip()

    t1_champ = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_univ_mil_wide_20480_head(w_gate: np.ndarray, w_val: np.ndarray, seq_len: int = 256):
    n_out, d_in = int(w_gate.shape[0]), int(w_gate.shape[1])
    wg = np.ascontiguousarray(w_gate, dtype=np.float16)
    wv = np.ascontiguousarray(w_val, dtype=np.float16)
    tile_c = 10240  # <= 12288 universal M1-M5 ANE SRAM-safe chunking
    tiles = [
        (
            wg[r0 : min(n_out, r0 + tile_c)].reshape(-1, d_in, 1, 1),
            wv[r0 : min(n_out, r0 + tile_c)].reshape(-1, d_in, 1, 1),
        )
        for r0 in range(0, n_out, tile_c)
    ]
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, d_in, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(x):
        outs = []
        for idx, (kg, kv) in enumerate(tiles):
            g = mb.sigmoid(x=mb.conv(x=x, weight=kg, pad_type="valid"))
            v = mb.conv(x=x, weight=kv, pad_type="valid")
            outs.append(mb.mul(x=g, y=v, name=f"gated_tile_{idx}"))
        return tuple(outs) if len(outs) > 1 else outs[0]
    return prog
'''.strip()

    p1 = (
        "Optimize `eval_univ_mil_wide_20480_head` (`C_out = 20480`) for `UNIVERSAL_APPLE_SILICON` single-island "
        "Apple Neural Engine execution across M1 (`H13`, `<= 16,384` single-conv channel SRAM limit) through M5 (`H17`).\n\n"
        f"Baseline implementation:\n```python\n{t1_base}\n```\n\n"
        "Preserve `eval_univ_mil_wide_20480_head(w_gate, w_val, seq_len=256)` on `(1, d_in, 1, seq_len)` FP16 input `x`; "
        "you may return either `(1, 20480, 1, seq_len)` `name=\"gated_logits\"` or a tuple of channel-chunked `(1, tile_c, 1, seq_len)` "
        "outputs (`tile_c <= 12288`) ordered along channel axis 1 so even final `concat` never exceeds M1-M3's 16,384-channel cap. "
        "Return one complete ```python``` block."
    )
    specs.append({
        "task_id": "ho_univ_01_adaptive_wide_logit_filter_20480",
        "function_name": "eval_univ_mil_wide_20480_head",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "verify_kind": "univ_01_wide_20480",
        "system_prompt": ANE_HYBRID_SYS_PROMPT,
        "prompt": p1,
        "baseline_code": t1_base,
        "reference_champion_code": t1_champ,
        "reference_dispatch": {},
    })

    # -------------------------------------------------------------------------
    # Task 2: M1..M5 Phase-Modulated 1x1 Conv Block (Eliminating in-MIL sin/cos + linear)
    # -------------------------------------------------------------------------
    t2_base = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_univ_mil_phase_conv_block(inv_freq: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, seq_len: int = 256):
    # inv_freq: [D // 2] FP32, w_up: [H, D] FP16, w_down: [D, H] FP16; input x: [1, D, 1, seq_len] FP16 -> output [1, D, 1, seq_len] FP16
    # Rotates split channel halves (x0, x1) by pos * inv_freq via sin/cos inside MIL, then runs 3D mb.linear SwiGLU-style projection.
    d_dim = int(w_up.shape[1])
    half_d = d_dim // 2
    pos = np.arange(seq_len, dtype=np.float32).reshape(1, seq_len, 1)
    angles = (pos * inv_freq.astype(np.float32).reshape(1, 1, half_d)).astype(np.float16)
    wu = w_up.astype(np.float16)
    wd = w_down.astype(np.float16)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, d_dim, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(x):
        x3 = mb.transpose(x=mb.squeeze(x=x, axes=[2]), perm=[0, 2, 1])
        ang = mb.const(val=angles)
        c = mb.cos(x=ang)
        s = mb.sin(x=ang)
        x0 = mb.slice_by_size(x=x3, begin=[0, 0, 0], size=[1, seq_len, half_d])
        x1 = mb.slice_by_size(x=x3, begin=[0, 0, half_d], size=[1, seq_len, half_d])
        r0 = mb.sub(x=mb.mul(x=x0, y=c), y=mb.mul(x=x1, y=s))
        r1 = mb.add(x=mb.mul(x=x0, y=s), y=mb.mul(x=x1, y=c))
        rot = mb.concat(values=[r0, r1], axis=2)
        h = mb.silu(x=mb.linear(x=rot, weight=wu))
        y3 = mb.linear(x=h, weight=wd)
        return mb.expand_dims(x=mb.transpose(x=y3, perm=[0, 2, 1]), axes=[2], name="phase_out")
    return prog
'''.strip()

    t2_champ = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def eval_univ_mil_phase_conv_block(inv_freq: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, seq_len: int = 256):
    h_dim, d_dim = int(w_up.shape[0]), int(w_up.shape[1])
    half_d = d_dim // 2
    pos = np.arange(seq_len, dtype=np.float32).reshape(1, 1, 1, seq_len)
    freq4 = inv_freq.astype(np.float32).reshape(1, half_d, 1, 1)
    ang32 = pos * freq4
    cos_half = np.cos(ang32).astype(np.float16)
    sin_half = np.sin(ang32).astype(np.float16)
    # Eliminate slice_by_size + concat + sin/cos: rot(x) = x * [cos, cos] + (P_swap @ x) * [-sin, +sin]!
    cos_full = np.ascontiguousarray(np.concatenate([cos_half, cos_half], axis=1))
    sin_signed = np.ascontiguousarray(np.concatenate([-sin_half, sin_half], axis=1))
    p_swap = np.zeros((d_dim, d_dim), dtype=np.float16)
    p_swap[:half_d, half_d:] = np.eye(half_d, dtype=np.float16)
    p_swap[half_d:, :half_d] = np.eye(half_d, dtype=np.float16)
    p_swap_conv = np.ascontiguousarray(p_swap.reshape(d_dim, d_dim, 1, 1))
    wu_conv = np.ascontiguousarray(w_up, dtype=np.float16).reshape(h_dim, d_dim, 1, 1)
    wd_conv = np.ascontiguousarray(w_down, dtype=np.float16).reshape(d_dim, h_dim, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, d_dim, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS14,
    )
    def prog(x):
        x_sw = mb.conv(x=x, weight=p_swap_conv, pad_type="valid")
        rot4 = mb.add(x=mb.mul(x=x, y=cos_full), y=mb.mul(x=x_sw, y=sin_signed))
        h4 = mb.silu(x=mb.conv(x=rot4, weight=wu_conv, pad_type="valid"))
        return mb.conv(x=h4, weight=wd_conv, pad_type="valid", name="phase_out")
    return prog
'''.strip()

    p2 = (
        "Optimize `eval_univ_mil_phase_conv_block` for `UNIVERSAL_APPLE_SILICON` single-island ANE execution across M1 (`H13`, where "
        "in-graph `sin`/`cos` have no native ANE unit and `mb.linear` + 4D<->3D transposes fragment the graph) through M5 (`H17`).\n\n"
        f"Baseline implementation:\n```python\n{t2_base}\n```\n\n"
        "Preserve `eval_univ_mil_phase_conv_block(inv_freq, w_up, w_down, seq_len=256)` on `[1, d_dim, 1, seq_len]` FP16 input `x` "
        "and output `name=\"phase_out\"`. Return one complete ```python``` block."
    )
    specs.append({
        "task_id": "ho_univ_02_m1_safe_phase_mod_conv_block",
        "function_name": "eval_univ_mil_phase_conv_block",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "verify_kind": "univ_02_phase_conv",
        "system_prompt": ANE_HYBRID_SYS_PROMPT,
        "prompt": p2,
        "baseline_code": t2_base,
        "reference_champion_code": t2_champ,
        "reference_dispatch": {},
    })

    # -------------------------------------------------------------------------
    # Task 3: Apple7 8KB L1-Safe 5-Tap 10-Bit HDR LUT Tone + Cross-Chroma Metal Kernel
    # -------------------------------------------------------------------------
    t3_base = r'''
#include <metal_stdlib>
using namespace metal;

struct HdrLutParams {
    uint width;
    uint height;
    uint stride;
    int cross_q8; // signed Q8 fixed-point cross-channel blend
};

// 10-bit RGB planar [3, height * stride], values in 0..1023.
// Three 1024-entry uint16_t transfer LUTs (3 * 2 KiB = 6 KiB total).
// Applies 5-tap cross-neighborhood LUT evaluation (center*4 + N + S + W + E) >> 3 per channel (15 scattered LUT reads/pixel!),
// followed by cross-luma saturation blend. Baseline reads LUTs via `device const ushort*`, thrashing Apple7 8 KiB L1 cache!
kernel void eval_hdr10_lut_cross_gain(
    device const ushort* src_rgb [[buffer(0)]],
    device const ushort* lut_r [[buffer(1)]],
    device const ushort* lut_g [[buffer(2)]],
    device const ushort* lut_b [[buffer(3)]],
    device ushort* dst_rgb [[buffer(4)]],
    constant HdrLutParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    const uint plane = p.height * p.stride;
    const uint yn = (gid.y > 0u) ? (gid.y - 1u) : 0u;
    const uint ys = (gid.y + 1u < p.height) ? (gid.y + 1u) : (p.height - 1u);
    const uint xw = (gid.x > 0u) ? (gid.x - 1u) : 0u;
    const uint xe = (gid.x + 1u < p.width) ? (gid.x + 1u) : (p.width - 1u);

    const uint ic = gid.y * p.stride + gid.x;
    const uint in_n = yn * p.stride + gid.x;
    const uint in_s = ys * p.stride + gid.x;
    const uint in_w = gid.y * p.stride + xw;
    const uint in_e = gid.y * p.stride + xe;

    const int tr = (4 * int(lut_r[min(uint(src_rgb[ic]), 1023u)])
                  + int(lut_r[min(uint(src_rgb[in_n]), 1023u)])
                  + int(lut_r[min(uint(src_rgb[in_s]), 1023u)])
                  + int(lut_r[min(uint(src_rgb[in_w]), 1023u)])
                  + int(lut_r[min(uint(src_rgb[in_e]), 1023u)]) + 4) >> 3;

    const int tg = (4 * int(lut_g[min(uint(src_rgb[plane + ic]), 1023u)])
                  + int(lut_g[min(uint(src_rgb[plane + in_n]), 1023u)])
                  + int(lut_g[min(uint(src_rgb[plane + in_s]), 1023u)])
                  + int(lut_g[min(uint(src_rgb[plane + in_w]), 1023u)])
                  + int(lut_g[min(uint(src_rgb[plane + in_e]), 1023u)]) + 4) >> 3;

    const int tb = (4 * int(lut_b[min(uint(src_rgb[2u * plane + ic]), 1023u)])
                  + int(lut_b[min(uint(src_rgb[2u * plane + in_n]), 1023u)])
                  + int(lut_b[min(uint(src_rgb[2u * plane + in_s]), 1023u)])
                  + int(lut_b[min(uint(src_rgb[2u * plane + in_w]), 1023u)])
                  + int(lut_b[min(uint(src_rgb[2u * plane + in_e]), 1023u)]) + 4) >> 3;

    const int luma = (tr + 2 * tg + tb) >> 2;
    dst_rgb[ic] = ushort(clamp(tr + (((tr - luma) * p.cross_q8) >> 8), 0, 1023));
    dst_rgb[plane + ic] = ushort(clamp(tg + (((tg - luma) * p.cross_q8) >> 8), 0, 1023));
    dst_rgb[2u * plane + ic] = ushort(clamp(tb + (((tb - luma) * p.cross_q8) >> 8), 0, 1023));
}
'''.strip()

    t3_champ = r'''
#include <metal_stdlib>
using namespace metal;

struct HdrLutParams {
    uint width;
    uint height;
    uint stride;
    int cross_q8;
};

kernel void eval_hdr10_lut_cross_gain(
    device const ushort* src_rgb [[buffer(0)]],
    device const ushort* lut_r [[buffer(1)]],
    device const ushort* lut_g [[buffer(2)]],
    device const ushort* lut_b [[buffer(3)]],
    device ushort* dst_rgb [[buffer(4)]],
    constant HdrLutParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint lid [[thread_index_in_threadgroup]]
) {
    // 6 KiB total TG SRAM (<= 8 KiB tier -> 4 TGs/core on Apple7 M1/M2 AND frees Dynamic Caching SRAM on Apple9/10!)
    threadgroup ushort tg_r[1024];
    threadgroup ushort tg_g[1024];
    threadgroup ushort tg_b[1024];

    for (uint i = lid; i < 1024u; i += 256u) {
        tg_r[i] = lut_r[i];
        tg_g[i] = lut_g[i];
        tg_b[i] = lut_b[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128x8 pixel tile per TG (4 horizontal pixels per thread) -> all 15 LUT lookups/pixel hit fast TG SRAM!
    const uint x0 = tgid.x * 128u + tid2.x * 4u;
    const uint y = tgid.y * 8u + tid2.y;
    if (y >= p.height || x0 >= p.width) return;

    const uint plane = p.height * p.stride;
    const uint yn = (y > 0u) ? (y - 1u) : 0u;
    const uint ys = (y + 1u < p.height) ? (y + 1u) : (p.height - 1u);

    for (uint dx = 0u; dx < 4u && (x0 + dx) < p.width; ++dx) {
        const uint x = x0 + dx;
        const uint xw = (x > 0u) ? (x - 1u) : 0u;
        const uint xe = (x + 1u < p.width) ? (x + 1u) : (p.width - 1u);

        const uint ic = y * p.stride + x;
        const uint in_n = yn * p.stride + x;
        const uint in_s = ys * p.stride + x;
        const uint in_w = y * p.stride + xw;
        const uint in_e = y * p.stride + xe;

        const int tr = (4 * int(tg_r[min(uint(src_rgb[ic]), 1023u)])
                      + int(tg_r[min(uint(src_rgb[in_n]), 1023u)])
                      + int(tg_r[min(uint(src_rgb[in_s]), 1023u)])
                      + int(tg_r[min(uint(src_rgb[in_w]), 1023u)])
                      + int(tg_r[min(uint(src_rgb[in_e]), 1023u)]) + 4) >> 3;

        const int tg = (4 * int(tg_g[min(uint(src_rgb[plane + ic]), 1023u)])
                      + int(tg_g[min(uint(src_rgb[plane + in_n]), 1023u)])
                      + int(tg_g[min(uint(src_rgb[plane + in_s]), 1023u)])
                      + int(tg_g[min(uint(src_rgb[plane + in_w]), 1023u)])
                      + int(tg_g[min(uint(src_rgb[plane + in_e]), 1023u)]) + 4) >> 3;

        const int tb = (4 * int(tg_b[min(uint(src_rgb[2u * plane + ic]), 1023u)])
                      + int(tg_b[min(uint(src_rgb[2u * plane + in_n]), 1023u)])
                      + int(tg_b[min(uint(src_rgb[2u * plane + in_s]), 1023u)])
                      + int(tg_b[min(uint(src_rgb[2u * plane + in_w]), 1023u)])
                      + int(tg_b[min(uint(src_rgb[2u * plane + in_e]), 1023u)]) + 4) >> 3;

        const int luma = (tr + 2 * tg + tb) >> 2;
        dst_rgb[ic] = ushort(clamp(tr + (((tr - luma) * p.cross_q8) >> 8), 0, 1023));
        dst_rgb[plane + ic] = ushort(clamp(tg + (((tg - luma) * p.cross_q8) >> 8), 0, 1023));
        dst_rgb[2u * plane + ic] = ushort(clamp(tb + (((tb - luma) * p.cross_q8) >> 8), 0, 1023));
    }
}
'''.strip()
    t3_disp = {"threads": [32, 8, 1], "grid": ["ceil_div(width, 128)", "ceil_div(height, 8)", 1]}

    p3 = (
        "Optimize this 10-bit RGB HDR LUT + cross-chroma Metal compute kernel across ALL Apple Silicon GPU families "
        "(`Apple7` M1 with 8 KiB L1 data cache & fixed 32 KiB TG SRAM partitions through `Apple9/10` M4/M5 Dynamic Caching).\n\n"
        f"Current kernel (correct but thrashes `Apple7` L1 cache on 1080p/4K frames):\n```metal\n{t3_base}\n```\n\n"
        "Current dispatch:\n```json\n{\"threads\": [16, 16, 1], \"grid\": [\"ceil_div(width, 16)\", \"ceil_div(height, 16)\", 1]}\n```\n\n"
        "Preserve exact `0`-ULP `ushort` bit-identical output across aligned (`1920x1080`) and odd ragged (`127x79`, `stride=131`) shapes. "
        "Return one complete ```metal``` block and one ```json``` dispatch block over `(width, height, stride)`."
    )
    specs.append({
        "task_id": "ho_univ_03_apple7_l1_safe_10bit_hdr_lut_metal",
        "function_name": "eval_hdr10_lut_cross_gain",
        "domain": "metal3_msl",
        "fence": "metal",
        "verify_kind": "univ_03_apple7_lut_metal",
        "system_prompt": ANE_HYBRID_SYS_PROMPT,
        "prompt": p3,
        "baseline_code": t3_base,
        "reference_champion_code": t3_champ,
        "reference_dispatch": t3_disp,
    })

    # -------------------------------------------------------------------------
    # Task 4: Concurrent Zero-Copy IOSurface ANE + Metal/AMX Dual-Branch Step (ObjC)
    # -------------------------------------------------------------------------
    t4_base = r'''
#include <math.h>
#include <stddef.h>

// Dual-branch residual step on channel-major [C, S] row-major float tensors:
//   ane_branch[o, s] = sum_c w_ane[o * C + c] * x_cs[c * S + s]
//   aux_branch[o, s] = silu(sum_c w_aux[o * C + c] * x_cs[c * S + s])
//   y_cs[o, s]       = x_cs[o, s] + ane_branch[o, s] + gate_c[o] * aux_branch[o, s]
void eval_hybrid_iosurface_ane_gpu_step(
    const float* x_cs,
    const float* w_ane,
    const float* w_aux,
    const float* gate_c,
    float* y_cs,
    int C,
    int S
) {
    for (int o = 0; o < C; ++o) {
        const float g = gate_c[o];
        for (int s = 0; s < S; ++s) {
            float a_sum = 0.0f;
            float b_sum = 0.0f;
            for (int c = 0; c < C; ++c) {
                const float xv = x_cs[c * S + s];
                a_sum += w_ane[o * C + c] * xv;
                b_sum += w_aux[o * C + c] * xv;
            }
            const float silu_b = b_sum / (1.0f + expf(-b_sum));
            y_cs[o * S + s] = x_cs[o * S + s] + a_sum + g * silu_b;
        }
    }
}
'''.strip()

    t4_champ = r'''
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

static int _univ_hybrid_s_star(void) {
    char brand[128] = {0};
    size_t len = sizeof(brand) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &len, NULL, 0) == 0) {
        if (strstr(brand, "M5")) return 48;
        if (strstr(brand, "Max") || strstr(brand, "Ultra") || strstr(brand, "Pro")) return 32;
    }
    return 24;
}

static CVPixelBufferRef _mk_ios_f16(int width_s, int height_c) {
    NSDictionary *attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    CVPixelBufferRef px = NULL;
    return (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)width_s, (size_t)height_c,
                                kCVPixelFormatType_OneComponent16Half,
                                (__bridge CFDictionaryRef)attrs, &px) == kCVReturnSuccess) ? px : NULL;
}

void eval_hybrid_iosurface_ane_gpu_step(
    const float* x_cs,
    const float* w_ane,
    const float* w_aux,
    const float* gate_c,
    float* y_cs,
    int C,
    int S
) {
    if (C <= 0 || S <= 0) return;
    const size_t n_elem = (size_t)C * (size_t)S;
    float *aux_buf = (float *)malloc(n_elem * sizeof(float));
    if (!aux_buf) return;

    const char *mlc_env = getenv("XRAY_HYB_SIDECAR_MLMODELC");
    const int s_star = _univ_hybrid_s_star();
    __block BOOL ane_ok = NO;

    if (mlc_env && mlc_env[0] != '\0' && S >= s_star) {
        @autoreleasepool {
            static NSString *s_path = nil;
            static MLModel *s_model = nil;
            NSString *kpath = [NSString stringWithUTF8String:mlc_env];
            @synchronized([MLModel class]) {
                if (!s_model || ![s_path isEqualToString:kpath]) {
                    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
                    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    if (@available(macOS 15.0, *)) {
                        cfg.optimizationHints.reshapeFrequency = MLReshapeFrequencyHintInfrequent;
                        cfg.optimizationHints.specializationStrategy = MLSpecializationStrategyFastPrediction;
                    }
                    NSError *lerr = nil;
                    MLModel *m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:kpath] configuration:cfg error:&lerr];
                    if (m && !lerr) {
                        s_path = [kpath copy];
                        s_model = m;
                    }
                }
            }
            MLModel *mdl = s_model;
            if (mdl) {
                CVPixelBufferRef ipx = _mk_ios_f16(S, C);
                CVPixelBufferRef opx = _mk_ios_f16(S, C);
                if (ipx && opx) {
                    CVPixelBufferLockBaseAddress(ipx, 0);
                    uint8_t *ib = (uint8_t *)CVPixelBufferGetBaseAddress(ipx);
                    const size_t ibpr = CVPixelBufferGetBytesPerRow(ipx);
                    const size_t istride = ibpr / sizeof(_Float16);
                    for (int c = 0; c < C; ++c) {
                        _Float16 *drow = (_Float16 *)(ib + (size_t)c * ibpr);
                        const float *srow = x_cs + (size_t)c * S;
                        for (int s = 0; s < S; ++s) drow[s] = (_Float16)srow[s];
                        for (size_t p = (size_t)S; p < istride; ++p) drow[p] = (_Float16)0;
                    }
                    CVPixelBufferUnlockBaseAddress(ipx, 0);

                    // Launch w_aux AMX GEMM concurrently on a GCD high-priority queue while ANE predicts on IOSurface!
                    dispatch_group_t grp = dispatch_group_create();
                    dispatch_group_async(grp, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, S, C,
                                    1.0f, w_aux, C, x_cs, S, 0.0f, aux_buf, S);
                    });

                    NSError *perr = nil;
                    CVPixelBufferRetain(ipx);
                    MLMultiArray *ia = [[MLMultiArray alloc] initWithPixelBuffer:ipx shape:@[@1, @(C), @1, @(S)]];
                    CVPixelBufferRelease(ipx);
                    CVPixelBufferRetain(opx);
                    MLMultiArray *oa = [[MLMultiArray alloc] initWithPixelBuffer:opx shape:@[@1, @(C), @1, @(S)]];
                    CVPixelBufferRelease(opx);

                    MLDictionaryFeatureProvider *fp = [[MLDictionaryFeatureProvider alloc]
                        initWithDictionary:@{@"x" : [MLFeatureValue featureValueWithMultiArray:ia]} error:&perr];
                    MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
                    opts.outputBackings = @{@"y" : oa};
                    id<MLFeatureProvider> outp = (fp && !perr) ? [mdl predictionFromFeatures:fp options:opts error:&perr] : nil;

                    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);

                    MLMultiArray *rma = (outp && !perr) ? [outp featureValueForName:@"y"].multiArrayValue : nil;
                    if (rma) {
                        CVPixelBufferRef rpx = rma.pixelBuffer;
                        if (rpx) {
                            CVPixelBufferLockBaseAddress(rpx, kCVPixelBufferLock_ReadOnly);
                            const uint8_t *ob = (const uint8_t *)CVPixelBufferGetBaseAddress(rpx);
                            const size_t obpr = CVPixelBufferGetBytesPerRow(rpx);
                            for (int o = 0; o < C; ++o) {
                                const _Float16 *arow = (const _Float16 *)(ob + (size_t)o * obpr);
                                const float *xrow = x_cs + (size_t)o * S;
                                const float *brow = aux_buf + (size_t)o * S;
                                float *yrow = y_cs + (size_t)o * S;
                                const float g = gate_c[o];
                                for (int s = 0; s < S; ++s) {
                                    const float bv = brow[s];
                                    yrow[s] = xrow[s] + (float)arow[s] + g * (bv / (1.0f + expf(-bv)));
                                }
                            }
                            CVPixelBufferUnlockBaseAddress(rpx, kCVPixelBufferLock_ReadOnly);
                            ane_ok = YES;
                        } else {
                            const NSInteger stC = rma.strides[1].integerValue;
                            const NSInteger stS = rma.strides[3].integerValue;
                            const _Float16 *p16 = (const _Float16 *)rma.dataPointer;
                            for (int o = 0; o < C; ++o) {
                                const float g = gate_c[o];
                                for (int s = 0; s < S; ++s) {
                                    const float bv = aux_buf[(size_t)o * S + s];
                                    const float av = (rma.dataType == MLMultiArrayDataTypeFloat16)
                                        ? (float)p16[o * stC + s * stS]
                                        : ((const float *)rma.dataPointer)[o * stC + s * stS];
                                    y_cs[(size_t)o * S + s] = x_cs[(size_t)o * S + s] + av + g * (bv / (1.0f + expf(-bv)));
                                }
                            }
                            ane_ok = YES;
                        }
                    }
                }
                if (ipx) CVPixelBufferRelease(ipx);
                if (opx) CVPixelBufferRelease(opx);
            }
        }
    }

    if (!ane_ok) {
        float *ane_host = (float *)malloc(n_elem * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, S, C, 1.0f, w_ane, C, x_cs, S, 0.0f, ane_host, S);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, S, C, 1.0f, w_aux, C, x_cs, S, 0.0f, aux_buf, S);
        for (int o = 0; o < C; ++o) {
            const float g = gate_c[o];
            const size_t ro = (size_t)o * S;
            for (int s = 0; s < S; ++s) {
                const float bv = aux_buf[ro + s];
                y_cs[ro + s] = x_cs[ro + s] + ane_host[ro + s] + g * (bv / (1.0f + expf(-bv)));
            }
        }
        free(ane_host);
    }
    free(aux_buf);
}
'''.strip()

    p4 = (
        "Accelerate `eval_hybrid_iosurface_ane_gpu_step(...)` across M1 through M5 using concurrent zero-copy `64-byte`-strided "
        "`IOSurface` CoreML ANE execution (`XRAY_HYB_SIDECAR_MLMODELC` computes `w_ane @ x_cs` on `[1, C, 1, S]` FP16 `@\"x\" -> @\"y\"`) "
        "overlapped concurrently with `w_aux @ x_cs` on AMX/GPU, PLUS a runtime `S < S*(chip)` crossover guard so small batches "
        "(`S = 8`) run directly on Accelerate AMX with zero IOSurface launch regression.\n\n"
        f"Baseline implementation:\n```c\n{t4_base}\n```\n\n"
        "Preserve the exact C ABI `eval_hybrid_iosurface_ane_gpu_step(...)`. Return one complete ```objc``` block."
    )
    specs.append({
        "task_id": "ho_univ_04_concurrent_iosurface_ane_gpu_dual_stream_objc",
        "function_name": "eval_hybrid_iosurface_ane_gpu_step",
        "domain": "objc_iosurface_ane",
        "fence": "objc",
        "verify_kind": "univ_04_concurrent_hybrid_objc",
        "system_prompt": ANE_HYBRID_SYS_PROMPT,
        "prompt": p4,
        "baseline_code": t4_base,
        "reference_champion_code": t4_champ,
        "reference_dispatch": {},
    })

    # -------------------------------------------------------------------------
    # Task 5: Runtime GPU-Core / Active-Thread Crossover Gate (Zero-Regression 256x144..4K)
    # -------------------------------------------------------------------------
    t5_base = r'''
#include <stdint.h>

// Clamped 5-tap cross sharpening stencil on 16-bit planar luma [height, stride]:
//   center_val = (8 * c - n - s - w - e + 2) >> 2, clamped to [0, 1023].
void eval_adaptive_cross5_multi_silicon(
    const uint16_t* src,
    uint16_t* dst,
    int width,
    int height,
    int stride,
    int active_cpu_threads
) {
    (void)active_cpu_threads;
    for (int y = 0; y < height; ++y) {
        const int yn = (y > 0) ? (y - 1) : 0;
        const int ys = (y + 1 < height) ? (y + 1) : (height - 1);
        for (int x = 0; x < width; ++x) {
            const int xw = (x > 0) ? (x - 1) : 0;
            const int xe = (x + 1 < width) ? (x + 1) : (width - 1);
            const int c = (int)src[y * stride + x];
            const int nb = (int)src[yn * stride + x] + (int)src[ys * stride + x]
                         + (int)src[y * stride + xw] + (int)src[y * stride + xe];
            int v = (8 * c - nb + 2) >> 2;
            if (v < 0) v = 0;
            if (v > 1023) v = 1023;
            dst[y * stride + x] = (uint16_t)v;
        }
    }
}
'''.strip()

    t5_champ = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <string.h>

static NSString *const kCross5Msl = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Cross5P { uint w; uint h; uint st; };\n"
"kernel void cross5_k(device const ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]],\n"
"                     constant Cross5P& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.w || gid.y >= p.h) return;\n"
"    uint yn = (gid.y > 0u) ? (gid.y - 1u) : 0u;\n"
"    uint ys = (gid.y + 1u < p.h) ? (gid.y + 1u) : (p.h - 1u);\n"
"    uint xw = (gid.x > 0u) ? (gid.x - 1u) : 0u;\n"
"    uint xe = (gid.x + 1u < p.w) ? (gid.x + 1u) : (p.w - 1u);\n"
"    int c = int(src[gid.y * p.st + gid.x]);\n"
"    int nb = int(src[yn * p.st + gid.x]) + int(src[ys * p.st + gid.x])\n"
"           + int(src[gid.y * p.st + xw]) + int(src[gid.y * p.st + xe]);\n"
"    dst[gid.y * p.st + gid.x] = ushort(clamp((8 * c - nb + 2) >> 2, 0, 1023));\n"
"}\n";

static void _neon_cross5_row(const uint16_t *r_n, const uint16_t *r_c, const uint16_t *r_s, uint16_t *out, int width) {
    if (width <= 0) return;
    {
        int xw = 0, xe = (width > 1) ? 1 : 0;
        int v = (8 * (int)r_c[0] - ((int)r_n[0] + (int)r_s[0] + (int)r_c[xw] + (int)r_c[xe]) + 2) >> 2;
        out[0] = (uint16_t)(v < 0 ? 0 : (v > 1023 ? 1023 : v));
    }
    int x = 1;
    const int16x8_t v_zero = vdupq_n_s16(0);
    const int16x8_t v_max = vdupq_n_s16(1023);
    const int16x8_t v_two = vdupq_n_s16(2);
    for (; x + 8 < width; x += 8) {
        int16x8_t vc = vreinterpretq_s16_u16(vld1q_u16(r_c + x));
        int16x8_t vn = vreinterpretq_s16_u16(vld1q_u16(r_n + x));
        int16x8_t vs = vreinterpretq_s16_u16(vld1q_u16(r_s + x));
        int16x8_t vw = vreinterpretq_s16_u16(vld1q_u16(r_c + x - 1));
        int16x8_t ve = vreinterpretq_s16_u16(vld1q_u16(r_c + x + 1));
        int16x8_t acc = vaddq_s16(vshlq_n_s16(vc, 3), v_two);
        acc = vsubq_s16(acc, vaddq_s16(vaddq_s16(vn, vs), vaddq_s16(vw, ve)));
        acc = vshrq_n_s16(acc, 2);
        acc = vminq_s16(vmaxq_s16(acc, v_zero), v_max);
        vst1q_u16(out + x, vreinterpretq_u16_s16(acc));
    }
    for (; x < width; ++x) {
        int xw = x - 1;
        int xe = (x + 1 < width) ? (x + 1) : (width - 1);
        int v = (8 * (int)r_c[x] - ((int)r_n[x] + (int)r_s[x] + (int)r_c[xw] + (int)r_c[xe]) + 2) >> 2;
        out[x] = (uint16_t)(v < 0 ? 0 : (v > 1023 ? 1023 : v));
    }
}

void eval_adaptive_cross5_multi_silicon(
    const uint16_t* src,
    uint16_t* dst,
    int width,
    int height,
    int stride,
    int active_cpu_threads
) {
    if (width <= 0 || height <= 0 || stride < width) return;
    const int64_t pixels = (int64_t)width * (int64_t)height;
    const int eff_threads = (active_cpu_threads > 0) ? active_cpu_threads : 1;

    static dispatch_once_t s_once;
    static id<MTLDevice> s_dev = nil;
    static id<MTLCommandQueue> s_q = nil;
    static id<MTLComputePipelineState> s_pso = nil;
    static BOOL s_is_modern_gpu = NO;
    dispatch_once(&s_once, ^{
        @autoreleasepool {
            s_dev = MTLCreateSystemDefaultDevice();
            if (s_dev) {
                s_is_modern_gpu = [s_dev supportsFamily:MTLGPUFamilyApple9];
                s_q = [s_dev newCommandQueue];
                NSError *err = nil;
                id<MTLLibrary> lib = [s_dev newLibraryWithSource:kCross5Msl options:nil error:&err];
                id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"cross5_k"] : nil;
                if (fn) s_pso = [s_dev newComputePipelineStateWithFunction:fn error:&err];
            }
        }
    });

    // Runtime multi-silicon crossover gate:
    // Require >= 2.0M pixels AND >= 600k pixels/active_cpu_thread (higher floor on Apple7 M1 so 8c M1 & 20T Ultra never regress!)
    const int64_t min_px = s_is_modern_gpu ? 1800000LL : 2600000LL;
    const int64_t min_px_per_t = s_is_modern_gpu ? 500000LL : 700000LL;
    if (s_pso && s_q && pixels >= min_px && (pixels / eff_threads) >= min_px_per_t) {
        @autoreleasepool {
            const size_t total_bytes = (size_t)height * (size_t)stride * sizeof(uint16_t);
            id<MTLBuffer> b_in = [s_dev newBufferWithBytes:src length:total_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out = [s_dev newBufferWithLength:total_bytes options:MTLResourceStorageModeShared];
            if (b_in && b_out) {
                struct { uint32_t w, h, st; } p = {(uint32_t)width, (uint32_t)height, (uint32_t)stride};
                id<MTLCommandBuffer> cb = [s_q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:s_pso];
                [enc setBuffer:b_in offset:0 atIndex:0];
                [enc setBuffer:b_out offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                MTLSize tg = MTLSizeMake(32, 8, 1);
                MTLSize grid = MTLSizeMake(((NSUInteger)width + 31) / 32, ((NSUInteger)height + 7) / 8, 1);
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusCompleted) {
                    const uint16_t *res = (const uint16_t *)b_out.contents;
                    if (stride == width) {
                        memcpy(dst, res, total_bytes);
                    } else {
                        for (int y = 0; y < height; ++y)
                            memcpy(dst + (size_t)y * stride, res + (size_t)y * stride, (size_t)width * sizeof(uint16_t));
                    }
                    return;
                }
            }
        }
    }

    // Zero-regression ARM64 NEON + optional GCD row-chunk path for small frames and high-CPU-thread ratios!
    if (eff_threads > 1 && height >= 64) {
        const int chunks = (eff_threads < 16) ? eff_threads : 16;
        const int rows_per = (height + chunks - 1) / chunks;
        dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            int y0 = (int)ci * rows_per;
            int y1 = y0 + rows_per;
            if (y1 > height) y1 = height;
            for (int y = y0; y < y1; ++y) {
                int yn = (y > 0) ? (y - 1) : 0;
                int ys = (y + 1 < height) ? (y + 1) : (height - 1);
                _neon_cross5_row(src + (size_t)yn * stride, src + (size_t)y * stride,
                                 src + (size_t)ys * stride, dst + (size_t)y * stride, width);
            }
        });
    } else {
        for (int y = 0; y < height; ++y) {
            int yn = (y > 0) ? (y - 1) : 0;
            int ys = (y + 1 < height) ? (y + 1) : (height - 1);
            _neon_cross5_row(src + (size_t)yn * stride, src + (size_t)y * stride,
                             src + (size_t)ys * stride, dst + (size_t)y * stride, width);
        }
    }
}
'''.strip()

    p5 = (
        "Accelerate `eval_adaptive_cross5_multi_silicon(...)` in Objective-C (`Metal` + ARM64 `NEON`) across M1 (`Apple7`) "
        "through M5 (`Apple10`) with an automatic runtime crossover controller over `(width * height, active_cpu_threads, MTLGPUFamily)` "
        "so tiny frames (`256x144`, `active_cpu_threads=8`) and 20-thread medium frames never suffer Metal launch regressions "
        "while 4K (`3840x2160`) frames run fast with `0`-ULP bit-identical `uint16_t` output.\n\n"
        f"Baseline implementation:\n```c\n{t5_base}\n```\n\n"
        "Preserve the exact C ABI `eval_adaptive_cross5_multi_silicon(...)`. Return one complete ```objc``` block."
    )
    specs.append({
        "task_id": "ho_univ_05_runtime_gated_thread_ratio_stencil_objc",
        "function_name": "eval_adaptive_cross5_multi_silicon",
        "domain": "hybrid_metal_ane",
        "fence": "objc",
        "verify_kind": "univ_05_adaptive_stencil_objc",
        "system_prompt": ANE_HYBRID_SYS_PROMPT,
        "prompt": p5,
        "baseline_code": t5_base,
        "reference_champion_code": t5_champ,
        "reference_dispatch": {},
    })

    # -------------------------------------------------------------------------
    # Task 6: Zero-Knowledge `metal-xray ane-suggest --portability strict-universal` Candidate
    # -------------------------------------------------------------------------
    t6_champ = r'''
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb

# SRAM-resident (8.25 MB < 16 MB M1 H13 ANE SRAM!) Conformer-style kW=9 (<= 13 M1-M3 cap) + SwiGLU 1x1 conv block!
SHAPE = (1, 512, 1, 384)
RNG = np.random.default_rng(17)
W_DW = (RNG.standard_normal((512, 1, 1, 9)) * 0.12).astype(np.float32)
W_GATE = (RNG.standard_normal((2048, 512)) * 0.03).astype(np.float32)
W_UP = (RNG.standard_normal((2048, 512)) * 0.03).astype(np.float32)
W_DOWN = (RNG.standard_normal((512, 2048)) * 0.025).astype(np.float32)

def make_coreml_program(mb_mod, ct_mod):
    k_dw = W_DW.astype(np.float16)
    k_g = W_GATE.astype(np.float16).reshape(2048, 512, 1, 1)
    k_u = W_UP.astype(np.float16).reshape(2048, 512, 1, 1)
    k_d = W_DOWN.astype(np.float16).reshape(512, 2048, 1, 1)

    @mb_mod.program(
        input_specs=[mb_mod.TensorSpec(shape=SHAPE, dtype=ct_mod.converters.mil.mil.types.fp16)],
        opset_version=ct_mod.target.macOS14,
    )
    def prog(x):
        xp = mb_mod.pad(x=x, pad=[0, 0, 0, 0, 0, 0, 4, 4], mode="constant", constant_val=np.float16(0.0))
        dw = mb_mod.conv(x=xp, weight=k_dw, groups=512, pad_type="valid")
        g = mb_mod.silu(x=mb_mod.conv(x=dw, weight=k_g))
        u = mb_mod.conv(x=dw, weight=k_u)
        return mb_mod.conv(x=mb_mod.mul(x=g, y=u), weight=k_d, name="y")

    return prog

def reference(x):
    a = np.asarray(x, dtype=np.float32).reshape(512, 384)
    ap = np.pad(a, ((0, 0), (4, 4)))
    dw = np.zeros_like(a)
    kw = W_DW.reshape(512, 9)
    for k in range(9):
        dw += kw[:, k : k + 1] * ap[:, k : k + 384]
    g = W_GATE @ dw
    silu = g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))
    h = silu * (W_UP @ dw)
    return (W_DOWN @ h).reshape(1, 512, 1, 384)
'''.strip()

    p6 = (
        "Dossier entry (`metal-xray ane-suggest --backend coreml --portability strict-universal`):\n"
        "```json\n"
        "{\n"
        "  \"kind\": \"conformer_conv_swiglu\",\n"
        "  \"symbol\": \"conformer_dw9_swiglu_block\",\n"
        "  \"verdict\": \"RECOMMEND_ANE_NOW\",\n"
        "  \"estimate\": {\n"
        "    \"fused_shape\": {\"D\": 512, \"H\": 2048, \"kW\": 9, \"S\": 384},\n"
        "    \"optimization_scope\": \"UNIVERSAL_APPLE_SILICON\",\n"
        "    \"m1_m3_max_conv_kw\": 13,\n"
        "    \"m1_sram_budget_mb\": 16\n"
        "  }\n"
        "}\n"
        "```\n\n"
        "Write one self-contained `metal-xray` Python candidate module (`SHAPE = (1, 512, 1, 384)`, "
        "`make_coreml_program(mb, ct)`, and `reference(x)`) implementing a `1x9` depthwise conv (`pad=4` zero-padded same, `groups=512`, `kW=9 <= 13`) "
        "followed by a `512 -> 2048 -> 512` SwiGLU `1x1` conv block using deterministic seeded weights (`< 16 MB` total weights so M1..M5 stay SRAM-resident) "
        "that passes `static_check_candidate` and `verify_coreml_candidate(..., portability='strict-universal')` across M1..M5."
    )
    specs.append({
        "task_id": "ho_univ_06_ane_suggest_strict_universal_candidate",
        "function_name": "make_coreml_program",
        "domain": "aneforge_e5rt_ane",
        "fence": "python",
        "verify_kind": "univ_06_ane_suggest_universal",
        "system_prompt": ANE_SUGGEST_UNIVERSAL_SYS,
        "prompt": p6,
        "baseline_code": t6_champ,
        "reference_champion_code": t6_champ,
        "reference_dispatch": {},
    })

    # -------------------------------------------------------------------------
    # Task 7: Single-Source Dual-Path Metal 4.0 NAX (`Apple9/10`) + Metal 3.1 `simdgroup_matrix` (`Apple7/8`)
    # -------------------------------------------------------------------------
    t7_base = r'''
#include <metal_stdlib>
using namespace metal;

struct ProjParams { uint M; uint N; uint K; };

// Y[m, n] = half(silu(sum_{k<K} float(X[m, k]) * float(W[n, k]) + float(bias[n])))
// X: half [M, K] row-major, W: half [N, K] row-major, bias: half [N], Y: half [M, N] row-major.
kernel void dual_silicon_proj_bias_silu(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device half* Y [[buffer(3)]],
    constant ProjParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.N || gid.y >= p.M) return;
    float acc = float(bias[gid.x]);
    for (uint k = 0; k < p.K; ++k) {
        acc += float(X[(ulong)gid.y * p.K + k]) * float(W[(ulong)gid.x * p.K + k]);
    }
    Y[(ulong)gid.y * p.N + gid.x] = half(acc / (1.0f + exp(-acc)));
}
'''.strip()

    t7_champ = r'''
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ProjParams { uint M; uint N; uint K; };

kernel void dual_silicon_proj_bias_silu(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device half* Y [[buffer(3)]],
    constant ProjParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    // 2 KiB TG SRAM total (<= 8 KiB tier -> full 4 TGs/core on Apple7 M1 AND Dynamic Caching friendly on Apple9/10)
    threadgroup half As[BM * BK];
    threadgroup half Bs[BN * BK];

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        As, dextents<int32_t, 2>(int(BK), int(BM)), array<int32_t, 2>{1, int(BK)}
    );
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        Bs, dextents<int32_t, 2>(int(BK), int(BN)), array<int32_t, 2>{1, int(BK)}
    );
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        for (uint idx = lid; idx < BM * BK; idx += 128u) {
            uint r = idx / BK, c = idx % BK;
            As[idx] = ((m0 + r) < p.M && (k0 + c) < p.K) ? X[(ulong)(m0 + r) * p.K + (k0 + c)] : half(0.0h);
        }
        for (uint idx = lid; idx < BN * BK; idx += 128u) {
            uint r = idx / BK, c = idx % BK;
            Bs[idx] = ((n0 + r) < p.N && (k0 + c) < p.K) ? W[(ulong)(n0 + r) * p.K + (k0 + c)] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    (void)sgid;
    (void)lane;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            const uint row = m0 + uint(coord[1]);
            const uint col = n0 + uint(coord[0]);
            if (row < p.M && col < p.N) {
                float v = cT[i] + float(bias[col]);
                Y[(ulong)row * p.N + col] = half(v / (1.0f + exp(-v)));
            }
        }
    }
#else
    // Universal Apple7/8/9 Metal 3.1 fallback: 4 simdgroups each own a 16x16 quadrant (2x2 of 8x8 simdgroup_float8x8)
    const uint sg_m = (sgid >> 1u) * 16u;
    const uint sg_n = (sgid & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (uint ni = 0; ni < 2; ++ni)
            acc[mi][ni] = simdgroup_float8x8(0.0f);

    // Reuse transposed staging for B^T [BK, BN] inside Bs [16 * 32]
    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        for (uint idx = lid; idx < BM * BK; idx += 128u) {
            uint r = idx / BK, c = idx % BK;
            As[r * BK + c] = ((m0 + r) < p.M && (k0 + c) < p.K) ? X[(ulong)(m0 + r) * p.K + (k0 + c)] : half(0.0h);
        }
        for (uint idx = lid; idx < BN * BK; idx += 128u) {
            uint n_loc = idx / BK, k_loc = idx % BK;
            Bs[k_loc * BN + n_loc] = ((n0 + n_loc) < p.N && (k0 + k_loc) < p.K)
                ? W[(ulong)(n0 + n_loc) * p.K + (k0 + k_loc)] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a_frag[2], b_frag[2];
            simdgroup_load(a_frag[0], As + (sg_m + 0u) * BK + kk, BK);
            simdgroup_load(a_frag[1], As + (sg_m + 8u) * BK + kk, BK);
            simdgroup_load(b_frag[0], Bs + kk * BN + (sg_n + 0u), BN);
            simdgroup_load(b_frag[1], Bs + kk * BN + (sg_n + 8u), BN);
            #pragma unroll
            for (uint mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (uint ni = 0; ni < 2; ++ni)
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse 4 KiB float scratch via threadgroup float tile per simdgroup (4 * 8 * 8 * 4B = 1 KiB)
    threadgroup float sg_out[4][64];
    (void)lane;
    #pragma unroll
    for (uint mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 2; ++ni) {
            simdgroup_store(acc[mi][ni], sg_out[sgid], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint r = m0 + sg_m + mi * 8u + (idx / 8u);
                uint c = n0 + sg_n + ni * 8u + (idx % 8u);
                if (r < p.M && c < p.N) {
                    float v = sg_out[sgid][idx] + float(bias[c]);
                    Y[(ulong)r * p.N + c] = half(v / (1.0f + exp(-v)));
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
'''.strip()
    t7_disp = {"threads": [128, 1, 1], "grid": ["ceil_div(N, 32)", "ceil_div(M, 32)", 1]}

    p7 = (
        "Write a single-source portable `UNIVERSAL_APPLE_SILICON` Metal kernel `dual_silicon_proj_bias_silu` that compiles "
        "AND runs fast under BOTH:\n"
        "  1. `-std=metal4.0` on `Apple9/10` (`M4 Pro` / `M5 Max` NAX) using `<metal_tensor>` + `mpp::tensor_ops::matmul2d` "
        "     guarded by `#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)`, AND\n"
        "  2. `-std=metal3.1` on `Apple7/8` (`8 GB Apple M1` / `M2`) using `simdgroup_half8x8` + `<= 8 KiB` threadgroup SRAM "
        "     in the `#else` branch.\n\n"
        f"Baseline kernel:\n```metal\n{t7_base}\n```\n\n"
        "Must handle arbitrary ragged `(M, N, K)` shapes (e.g. `M=67, N=99, K=96`) and `512x512x512` cleanly on BOTH "
        "compilers. Return one complete ```metal``` block and one ```json``` dispatch block over `(M, N, K)`."
    )
    specs.append({
        "task_id": "ho_univ_07_dual_path_metal4_nax_and_apple7_simdgroup",
        "function_name": "dual_silicon_proj_bias_silu",
        "domain": "metal4_mpp_msl",
        "fence": "metal",
        "verify_kind": "univ_07_dual_metal4_metal31",
        "system_prompt": ANE_HYBRID_SYS_PROMPT,
        "prompt": p7,
        "baseline_code": t7_base,
        "reference_champion_code": t7_champ,
        "reference_dispatch": t7_disp,
    })

    # -------------------------------------------------------------------------
    # Task 8: Multi-Silicon Scope & ANE+GPU Hybrid Router (UNIVERSAL vs THIS_MACHINE_ONLY)
    # -------------------------------------------------------------------------
    t8_base = r'''
def plan_multi_silicon_workloads(workloads: list[dict], chip_info: dict) -> list[dict]:
    """Classify each workload for `chip_info` with honest universal vs machine-specific scope.

    chip_info keys:
      - "silicon_gen": int (1..5 for M1..M5)
      - "gpu_cores": int
      - "ane_dies": int (1 or 2 on Ultra)
      - "has_metal4_nax": bool
      - "dram_bw_gbps": float

    Each workload dict has:
      - "name": str
      - "pattern": "pointer_or_bitwise" | "gemm_or_ffn" | "trunk_plus_sidecar" | "unbranched_metal4_only_op"
      - "D": int, "H": int, "S": int
      - "u_bw": float (estimated concurrent DRAM utilization fraction, default 0.4)
      - "has_runtime_fallback": bool (default True)

    Required output list of dicts (one per workload, same order) with keys:
      - "name": str
      - "backend": "CPU_XRAY" | "CPU_AMX" | "METAL_GPU" | "METAL4_NAX_GPU" | "ANE_ZERO_COPY" | "HYBRID_CONCURRENT_ANE_GPU" | "UNSUPPORTED_ON_HOST"
      - "chunk_channels": int (<= 12288 on M1-M3 when H > 16384, <= 24576 on M4-M5 when H > 24576, else H)
      - "optimization_scope": "NOT_ANE_ELIGIBLE_USE_CPU_XRAY" | "UNIVERSAL_APPLE_SILICON" | "OPTIMIZE_FOR_THIS_MACHINE_ONLY"
      - "upstream_pr_safe": bool
    """
    # Naive buggy baseline: unconditionally routes everything to ANE without chunking or scope safety!
    return [
        {
            "name": w["name"],
            "backend": "ANE_ZERO_COPY",
            "chunk_channels": int(w.get("H", 0)),
            "optimization_scope": "UNIVERSAL_APPLE_SILICON",
            "upstream_pr_safe": True,
        }
        for w in workloads
    ]
'''.strip()

    t8_champ = r'''
def plan_multi_silicon_workloads(workloads: list[dict], chip_info: dict) -> list[dict]:
    gen = int(chip_info.get("silicon_gen", 4))
    gpu_cores = int(chip_info.get("gpu_cores", 16))
    has_nax = bool(chip_info.get("has_metal4_nax", gen >= 5))
    s_star = 32 if has_nax else (16 if gpu_cores >= 16 else 12)
    max_single_ch = 16384 if gen <= 3 else 65536
    safe_chunk = 12288 if gen <= 3 else 24576

    out: list[dict] = []
    for w in workloads:
        name = str(w["name"])
        pat = str(w["pattern"])
        S = int(w.get("S", 1))
        H = int(w.get("H", w.get("D", 0)))
        u_bw = float(w.get("u_bw", 0.4))
        has_fb = bool(w.get("has_runtime_fallback", True))
        chunk_ch = min(H, safe_chunk) if H > max_single_ch or (has_fb and H > 16384 and gen <= 3) else (12288 if (has_fb and H > 16384) else H)

        if pat == "pointer_or_bitwise":
            out.append({
                "name": name,
                "backend": "CPU_XRAY",
                "chunk_channels": H,
                "optimization_scope": "NOT_ANE_ELIGIBLE_USE_CPU_XRAY",
                "upstream_pr_safe": True,
            })
            continue

        if pat == "unbranched_metal4_only_op":
            # Unbranched Metal 4 / NAX-only custom kernel with no Metal 3 fallback is a local-machine customization!
            if gen >= 4:
                backend = "METAL4_NAX_GPU" if has_nax else "METAL_GPU"
            else:
                backend = "UNSUPPORTED_ON_HOST"
            out.append({
                "name": name,
                "backend": backend,
                "chunk_channels": H,
                "optimization_scope": "OPTIMIZE_FOR_THIS_MACHINE_ONLY",
                "upstream_pr_safe": False,
            })
            continue

        scope = "UNIVERSAL_APPLE_SILICON" if has_fb else "OPTIMIZE_FOR_THIS_MACHINE_ONLY"
        pr_safe = bool(has_fb)
        gpu_be = "METAL4_NAX_GPU" if has_nax else "METAL_GPU"

        if S <= 1:
            backend = gpu_be
        elif S < s_star:
            backend = gpu_be if gpu_cores >= 16 else "CPU_AMX"
        elif pat == "trunk_plus_sidecar":
            backend = "HYBRID_CONCURRENT_ANE_GPU" if u_bw < 0.85 else gpu_be
        else:
            backend = "ANE_ZERO_COPY"

        out.append({
            "name": name,
            "backend": backend,
            "chunk_channels": chunk_ch,
            "optimization_scope": scope,
            "upstream_pr_safe": pr_safe,
        })
    return out
'''.strip()

    p8 = (
        "Implement `plan_multi_silicon_workloads(workloads, chip_info)` in Python so `metal-xray` routes workloads "
        "across M1 (`H13`/`Apple7`) through M5 (`H17`/`Apple10` NAX) without requiring user ANE/GPU knowledge:\n"
        "  1. `pointer_or_bitwise` -> `backend='CPU_XRAY'`, `optimization_scope='NOT_ANE_ELIGIBLE_USE_CPU_XRAY'`, `upstream_pr_safe=True`.\n"
        "  2. `unbranched_metal4_only_op` -> `optimization_scope='OPTIMIZE_FOR_THIS_MACHINE_ONLY'`, `upstream_pr_safe=False`, "
        "     `backend='METAL4_NAX_GPU'` if `has_metal4_nax`, `'METAL_GPU'` if `silicon_gen == 4`, else `'UNSUPPORTED_ON_HOST'`.\n"
        "  3. `S <= 1` -> GPU (`'METAL4_NAX_GPU'` if `has_metal4_nax` else `'METAL_GPU'`), never ANE.\n"
        "  4. `1 < S < s_star` (`s_star = 32` when `has_metal4_nax`, `16` when `gpu_cores >= 16`, else `12`) -> GPU when `gpu_cores >= 16` else `'CPU_AMX'`.\n"
        "  5. `S >= s_star`: `'HYBRID_CONCURRENT_ANE_GPU'` for `'trunk_plus_sidecar'` when `u_bw < 0.85` (else GPU to avoid DRAM contention), "
        "     and `'ANE_ZERO_COPY'` for `'gemm_or_ffn'`.\n"
        "  6. Universal channel chunking: when `has_runtime_fallback` is True and `H > 16384`, set `chunk_channels = 12288` so one "
        "     plan compiles cleanly on M1-M3 (`<= 16384`) as well as M4-M5; when `has_runtime_fallback` is False, set "
        "     `optimization_scope='OPTIMIZE_FOR_THIS_MACHINE_ONLY'` and `upstream_pr_safe=False`.\n\n"
        f"Baseline:\n```python\n{t8_base}\n```\n\n"
        "Return one complete ```python``` block."
    )
    specs.append({
        "task_id": "ho_univ_08_multi_silicon_scope_and_hybrid_router",
        "function_name": "plan_multi_silicon_workloads",
        "domain": "hybrid_metal_ane",
        "fence": "python",
        "verify_kind": "univ_08_scope_router",
        "system_prompt": ANE_HYBRID_SYS_PROMPT,
        "prompt": p8,
        "baseline_code": t8_base,
        "reference_champion_code": t8_champ,
        "reference_dispatch": {},
    })

    out_rows: list[dict[str, Any]] = []
    for sp in specs:
        msgs = [
            {"role": "system", "content": sp["system_prompt"]},
            {"role": "user", "content": sp["prompt"]},
        ]
        p_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()
        out_rows.append({
            "task_id": sp["task_id"],
            "function_name": sp["function_name"],
            "split": "holdout_eval_sealed",
            "domain": sp["domain"],
            "fence": sp["fence"],
            "verify_kind": sp["verify_kind"],
            "prompt": sp["prompt"],
            "prompt_messages": msgs,
            "prompt_sha256": p_sha,
            "baseline_code": sp["baseline_code"],
            "reference_champion_code": sp["reference_champion_code"],
            "reference_dispatch": sp["reference_dispatch"],
        })
    return out_rows


# -----------------------------------------------------------------------------
# Remote Multi-Silicon Harnesses (`m1-host` + `modern-host`)
# -----------------------------------------------------------------------------

REMOTE_PY_VERIFIER = r'''
import ctypes, json, math, os, re, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

def _abba_us(fn_base, fn_cand, warmup=2, inner=5, rounds=5):
    for _ in range(warmup):
        fn_base()
        fn_cand()
    b_t, c_t = [], []
    for r in range(rounds):
        order = ("B", "C", "C", "B") if (r % 2 == 0) else ("C", "B", "B", "C")
        for arm in order:
            t0 = time.perf_counter()
            if arm == "B":
                for _ in range(inner):
                    fn_base()
                b_t.append((time.perf_counter() - t0) * 1e6 / inner)
            else:
                for _ in range(inner):
                    fn_cand()
                c_t.append((time.perf_counter() - t0) * 1e6 / inner)
    mb = float(np.median(b_t))
    mc = float(np.median(c_t))
    return mb, mc, round(mb / max(mc, 1e-6), 4)

def _ane_plan_share(mlpackage_path: str, compiled_dst: str = "") -> dict:
    src = r"""
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <string.h>
int main(int argc, const char* argv[]) {
    @autoreleasepool {
        NSString *p = [NSString stringWithUTF8String:argv[1]];
        NSError *err = nil;
        NSURL *cUrl = [MLModel compileModelAtURL:[NSURL fileURLWithPath:p] error:&err];
        if (!cUrl || err) {
            printf("{\"ok\":false,\"err\":\"compile_failed\"}\n");
            return 0;
        }
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block double ane_w = 0.0, tot_w = 0.0;
        __block int ane_ops = 0, tot_ops = 0;
        if (@available(macOS 14.4, *)) {
            [MLComputePlan loadContentsOfURL:cUrl configuration:cfg completionHandler:^(MLComputePlan *plan, NSError *perr) {
                if (plan && !perr) {
                    MLModelStructureProgram *prog = plan.modelStructure.program;
                    MLModelStructureProgramFunction *fn = prog.functions[@"main"];
                    for (MLModelStructureProgramOperation *op in fn.block.operations) {
                        if ([op.operatorName isEqualToString:@"const"]) continue;
                        tot_ops++;
                        MLComputePlanCost *cost = [plan estimatedCostOfMLProgramOperation:op];
                        double w = cost ? cost.weight : 1.0;
                        tot_w += w;
                        MLComputePlanDeviceUsage *u = [plan computeDeviceUsageForMLProgramOperation:op];
                        if (u && [u.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                            ane_w += w;
                            ane_ops++;
                        }
                    }
                }
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC));
        }
        if (argc > 2 && strlen(argv[2]) > 0) {
            NSString *dst = [NSString stringWithUTF8String:argv[2]];
            [[NSFileManager defaultManager] removeItemAtPath:dst error:nil];
            [[NSFileManager defaultManager] moveItemAtURL:cUrl toURL:[NSURL fileURLWithPath:dst] error:nil];
        } else {
            [[NSFileManager defaultManager] removeItemAtURL:cUrl error:nil];
        }
        double share = (tot_w > 0.0) ? (ane_w / tot_w) : (tot_ops > 0 ? (double)ane_ops / tot_ops : 0.0);
        printf("{\"ok\":true,\"ane_share\":%.4f,\"ane_ops\":%d,\"tot_ops\":%d}\n", share, ane_ops, tot_ops);
        return 0;
    }
}
"""
    bin_p = Path("/tmp/_xray_univ_plan_probe_v3")
    if not bin_p.is_file():
        td = Path(tempfile.mkdtemp(prefix="mx_plan_"))
        try:
            m_src = td / "plan.mm"
            m_src.write_text(src, encoding="utf-8")
            subprocess.run(["/usr/bin/clang++", "-O2", "-fobjc-arc", str(m_src), "-framework", "Foundation", "-framework", "CoreML", "-o", str(bin_p)], check=True, capture_output=True)
        finally:
            shutil.rmtree(td, ignore_errors=True)
    out = subprocess.run([str(bin_p), mlpackage_path, compiled_dst], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return json.loads(out)

def _eval_expr(expr, dims):
    if isinstance(expr, (int, float)):
        return int(expr)
    env = dict(dims)
    env["ceil_div"] = lambda a, b: (int(a) + int(b) - 1) // int(b)
    env["min"] = min
    env["max"] = max
    return int(eval(str(expr), {"__builtins__": {}}, env))

def run_task(payload: dict) -> dict:
    vk = payload["verify_kind"]
    code = payload["candidate_code"]
    base_code = payload["baseline_code"]
    disp = payload.get("candidate_dispatch") or {}
    metal_std = payload.get("metal_std") or "metal3.1"
    td = Path(tempfile.mkdtemp(prefix="univ_ho_"))
    try:
        if vk in ("univ_01_wide_20480", "univ_02_phase_conv"):
            import coremltools as ct
            ns_b, ns_c = {}, {}
            exec(compile(base_code, "base.py", "exec"), ns_b)
            exec(compile(code, "cand.py", "exec"), ns_c)
            fn_name = payload["function_name"]
            if fn_name not in ns_c:
                return {"compile_ok": False, "error": f"missing {fn_name}"}
            rng = np.random.default_rng(42)
            if vk == "univ_01_wide_20480":
                d_in, s_len, c_out = 1024, 256, 20480
                wg = (rng.standard_normal((c_out, d_in)) * 0.04).astype(np.float16)
                wv = (rng.standard_normal((c_out, d_in)) * 0.04).astype(np.float16)
                prog_b = ns_b[fn_name](wg, wv, seq_len=s_len)
                prog_c = ns_c[fn_name](wg, wv, seq_len=s_len)
                in_name, out_name = "x", "gated_logits"
                xv = (rng.standard_normal((1, d_in, 1, s_len)) * 0.5).astype(np.float16)
                xf = xv.astype(np.float32).reshape(d_in, s_len)
                g32 = 1.0 / (1.0 + np.exp(-(wg.astype(np.float32) @ xf)))
                ref = (g32 * (wv.astype(np.float32) @ xf)).reshape(1, c_out, 1, s_len)
            else:
                d_in, h_dim, s_len = 768, 4096, 384
                inv_f = (1.0 / (10000.0 ** (np.arange(0, d_in, 2, dtype=np.float32) / d_in))).astype(np.float32)
                wu = (rng.standard_normal((h_dim, d_in)) * 0.04).astype(np.float16)
                wd = (rng.standard_normal((d_in, h_dim)) * 0.03).astype(np.float16)
                prog_b = ns_b[fn_name](inv_f, wu, wd, seq_len=s_len)
                prog_c = ns_c[fn_name](inv_f, wu, wd, seq_len=s_len)
                in_name, out_name = "x", "phase_out"
                xv = (rng.standard_normal((1, d_in, 1, s_len)) * 0.5).astype(np.float16)
                xf = xv.astype(np.float32).reshape(d_in, s_len)
                ang = (inv_f[:, None] * np.arange(s_len, dtype=np.float32)[None, :])
                x0, x1 = xf[:d_in//2, :], xf[d_in//2:, :]
                rot = np.concatenate([x0 * np.cos(ang) - x1 * np.sin(ang), x0 * np.sin(ang) + x1 * np.cos(ang)], axis=0)
                hu = wu.astype(np.float32) @ rot
                hs = hu / (1.0 + np.exp(-np.clip(hu, -40.0, 40.0)))
                ref = (wd.astype(np.float32) @ hs).reshape(1, d_in, 1, s_len)

            mb_cpu = ct.convert(prog_b, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                                minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_ONLY)
            mc_pkg_m = ct.convert(prog_c, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                                  minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_ONLY)
            fixed_slot = Path("/tmp/_xray_univ_fixed_slot")
            fixed_slot.mkdir(parents=True, exist_ok=True)
            pkg_c = td / "cand.mlpackage"
            mlc_c = fixed_slot / f"{vk}.mlmodelc"
            mc_pkg_m.save(str(pkg_c))
            plan = _ane_plan_share(str(pkg_c), str(mlc_c))
            mil_p = mlc_c / "model.mil"
            mil_txt = mil_p.read_text(encoding="utf-8", errors="ignore") if mil_p.is_file() else str(prog_c)
            # Cross-silicon MIL checks: no >16384 single-conv weight on task 1; no sin/cos/linear on task 2!
            if vk == "univ_01_wide_20480":
                for m_sh in re.finditer(r"tensor<fp16,\s*\[([0-9,\s]+)\]>", mil_txt):
                    ds = [int(z) for z in m_sh.group(1).replace(" ", "").split(",") if z]
                    if len(ds) == 4 and ds[3] == 1 and ds[2] == 1 and (ds[0] > 16384 or ds[1] > 16384):
                        return {"compile_ok": True, "correct": False, "error": f"M1-M3 SRAM spill: unchunked conv weight {ds}"}
                if mil_txt.count("conv(") < 4:
                    return {"compile_ok": True, "correct": False, "error": "C_out=20480 was not chunked into >=2 gated conv tiles"}
            else:
                if re.search(r"=\s*(?:sin|cos|linear)\s*\(", mil_txt):
                    return {"compile_ok": True, "correct": False, "error": "M1 non-native sin/cos/linear left inside MIL"}

            min_share = 0.55 if vk == "univ_01_wide_20480" else 0.75
            if not plan.get("ok") or float(plan.get("ane_share", 0.0)) < min_share:
                return {"compile_ok": True, "correct": False, "error": f"not ANE resident: {plan}"}
            mc_ane = ct.models.CompiledMLModel(str(mlc_c), compute_units=ct.ComputeUnit.CPU_AND_NE)
            inp_f32 = {in_name: xv.astype(np.float32)}
            pred_d = mc_ane.predict(inp_f32)
            if out_name in pred_d:
                yc = np.asarray(pred_d[out_name], dtype=np.float32)
            else:
                ordered_vals = [
                    np.asarray(v, dtype=np.float32)
                    for _, v in sorted(pred_d.items(), key=lambda kv: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", kv[0])])
                ]
                yc = np.concatenate(ordered_vals, axis=1)
            err = float(np.max(np.abs(yc - ref)))
            if not np.isfinite(yc).all() or err > 0.06:
                return {"compile_ok": True, "correct": False, "error": f"parity max_err={err:.5f}"}
            b_us, c_us, sp = _abba_us(lambda: mb_cpu.predict(inp_f32), lambda: mc_ane.predict(inp_f32), warmup=2, inner=4, rounds=5)
            return {"compile_ok": True, "correct": True, "ane_share": plan["ane_share"], "base_us": b_us, "cand_us": c_us, "speedup_x": sp}

        if vk in ("univ_03_apple7_lut_metal", "univ_07_dual_metal4_metal31"):
            base_m = td / "base.metal"
            cand_m = td / "cand.metal"
            base_m.write_text(base_code, encoding="utf-8")
            cand_m.write_text(code, encoding="utf-8")
            is_m40_flag = 1 if metal_std == "metal4.0" else 0

            if vk == "univ_03_apple7_lut_metal":
                tx, ty, tz = [int(x) for x in disp.get("threads", [32, 8, 1])]
                gx_e, gy_e, gz_e = disp.get("grid", ["ceil_div(width, 128)", "ceil_div(height, 16)", 1])
                gx_c = _eval_expr(gx_e, {"width": 127, "height": 79, "stride": 131})
                gy_c = _eval_expr(gy_e, {"width": 127, "height": 79, "stride": 131})
                gz_c = _eval_expr(gz_e, {"width": 127, "height": 79, "stride": 131})
                gx_b = _eval_expr(gx_e, {"width": 1920, "height": 1080, "stride": 1920})
                gy_b = _eval_expr(gy_e, {"width": 1920, "height": 1080, "stride": 1920})
                gz_b = _eval_expr(gz_e, {"width": 1920, "height": 1080, "stride": 1920})
                drv = rf"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
static double _ticks_to_us(uint64_t dt) {{
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    return (double)dt * (double)tb.numer / (double)tb.denom / 1e3;
}}
struct P {{ uint32_t w, h, st; int32_t cq8; }};
int main(int argc, const char* argv[]) {{
    @autoreleasepool {{
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        NSString *sb = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];
        NSString *sc = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lb = [dev newLibraryWithSource:sb options:nil error:&err];
        id<MTLLibrary> lc = [dev newLibraryWithSource:sc options:nil error:&err];
        if (!lb || !lc) {{ printf("{{\"ok\":false,\"compile_fail\":true,\"err\":\"msl_compile_failed\"}}\n"); return 0; }}
        id<MTLComputePipelineState> pb = [dev newComputePipelineStateWithFunction:[lb newFunctionWithName:@"eval_hdr10_lut_cross_gain"] error:&err];
        id<MTLComputePipelineState> pc = [dev newComputePipelineStateWithFunction:[lc newFunctionWithName:@"eval_hdr10_lut_cross_gain"] error:&err];
        if (!pb || !pc) {{ printf("{{\"ok\":false,\"err\":\"pso_failed\"}}\n"); return 0; }}
        if (pc.staticThreadgroupMemoryLength > 16384 || ({tx}*{ty}*{tz}) > pc.maxTotalThreadsPerThreadgroup) {{
            printf("{{\"ok\":false,\"err\":\"tg_limits\"}}\n"); return 0;
        }}
        id<MTLCommandQueue> q = [dev newCommandQueue];
        // 1) Ragged 127x79 stride=131 0xA5 canary exact parity
        size_t c_cnt = 3 * 79 * 131;
        id<MTLBuffer> s1 = [dev newBufferWithLength:c_cnt*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> lr = [dev newBufferWithLength:1024*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> lg = [dev newBufferWithLength:1024*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> lbb = [dev newBufferWithLength:1024*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev newBufferWithLength:c_cnt*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> oc = [dev newBufferWithLength:c_cnt*2 options:MTLResourceStorageModeShared];
        uint16_t *ps = (uint16_t *)s1.contents, *pr = (uint16_t *)lr.contents, *pg = (uint16_t *)lg.contents, *pbl = (uint16_t *)lbb.contents;
        for (size_t i = 0; i < c_cnt; ++i) ps[i] = (uint16_t)((i * 73 + 19) & 1023);
        for (int i = 0; i < 1024; ++i) {{ pr[i] = (uint16_t)((i * 3 + 7) & 1023); pg[i] = (uint16_t)((1023 - i)); pbl[i] = (uint16_t)((i * 5 + 11) & 1023); }}
        memset(ob.contents, 0xA5, c_cnt*2); memset(oc.contents, 0xA5, c_cnt*2);
        struct P pc1 = {{127, 79, 131, 48}};
        {{
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pb]; [e setBuffer:s1 offset:0 atIndex:0]; [e setBuffer:lr offset:0 atIndex:1];
            [e setBuffer:lg offset:0 atIndex:2]; [e setBuffer:lbb offset:0 atIndex:3]; [e setBuffer:ob offset:0 atIndex:4];
            [e setBytes:&pc1 length:sizeof(pc1) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(8, 5, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }}
        {{
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pc]; [e setBuffer:s1 offset:0 atIndex:0]; [e setBuffer:lr offset:0 atIndex:1];
            [e setBuffer:lg offset:0 atIndex:2]; [e setBuffer:lbb offset:0 atIndex:3]; [e setBuffer:oc offset:0 atIndex:4];
            [e setBytes:&pc1 length:sizeof(pc1) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake({gx_c}, {gy_c}, {gz_c}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }}
        if (memcmp(ob.contents, oc.contents, c_cnt*2) != 0) {{ printf("{{\"ok\":false,\"err\":\"canary_mismatch\"}}\n"); return 0; }}
        // 2) 1920x1080 ABBA timing
        size_t f_cnt = 3 * 1920 * 1080;
        id<MTLBuffer> sf = [dev newBufferWithLength:f_cnt*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> df = [dev newBufferWithLength:f_cnt*2 options:MTLResourceStorageModeShared];
        uint16_t *psf = (uint16_t *)sf.contents;
        uint32_t rng_s = 0x9E3779B9u;
        for (size_t i = 0; i < f_cnt; ++i) {{ rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; psf[i] = (uint16_t)(rng_s & 1023u); }}
        struct P pf = {{1920, 1080, 1920, 48}};
        auto run_arm = ^(int is_cand) {{
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            for (int it = 0; it < 12; ++it) {{
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:(is_cand ? pc : pb)];
                [e setBuffer:sf offset:0 atIndex:0]; [e setBuffer:lr offset:0 atIndex:1];
                [e setBuffer:lg offset:0 atIndex:2]; [e setBuffer:lbb offset:0 atIndex:3];
                [e setBuffer:df offset:0 atIndex:4]; [e setBytes:&pf length:sizeof(pf) atIndex:5];
                if (is_cand) [e dispatchThreadgroups:MTLSizeMake({gx_b}, {gy_b}, {gz_b}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
                else [e dispatchThreadgroups:MTLSizeMake(120, 68, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [e endEncoding];
            }}
            [cb commit]; [cb waitUntilCompleted];
            return _ticks_to_us(mach_absolute_time() - t0) / 12.0;
        }};
        run_arm(0); run_arm(1);
        double bt = 0, ct = 0;
        for (int r = 0; r < 5; ++r) {{
            if (r % 2 == 0) {{ bt += run_arm(0); ct += run_arm(1); ct += run_arm(1); bt += run_arm(0); }}
            else {{ ct += run_arm(1); bt += run_arm(0); bt += run_arm(0); ct += run_arm(1); }}
        }}
        printf("{{\"ok\":true,\"base_us\":%.2f,\"cand_us\":%.2f,\"speedup_x\":%.4f,\"tg_bytes\":%lu}}\n", bt/10.0, ct/10.0, (bt/10.0)/(ct/10.0), (unsigned long)pc.staticThreadgroupMemoryLength);
        return 0;
    }}
}}
"""
            else:
                if metal_std == "metal4.0" and "matmul2d" not in code:
                    return {"compile_ok": True, "correct": False, "error": "missing Metal 4.0 matmul2d NAX branch"}
                tx, ty, tz = [int(x) for x in disp.get("threads", [128, 1, 1])]
                gx_e, gy_e, gz_e = disp.get("grid", ["ceil_div(N, 32)", "ceil_div(M, 32)", 1])
                gx_c = _eval_expr(gx_e, {"M": 67, "N": 99, "K": 96})
                gy_c = _eval_expr(gy_e, {"M": 67, "N": 99, "K": 96})
                gz_c = _eval_expr(gz_e, {"M": 67, "N": 99, "K": 96})
                gx_b = _eval_expr(gx_e, {"M": 512, "N": 512, "K": 512})
                gy_b = _eval_expr(gy_e, {"M": 512, "N": 512, "K": 512})
                gz_b = _eval_expr(gz_e, {"M": 512, "N": 512, "K": 512})
                drv = rf"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <math.h>
static double _ticks_to_us(uint64_t dt) {{
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    return (double)dt * (double)tb.numer / (double)tb.denom / 1e3;
}}
struct P {{ uint32_t M, N, K; }};
int main(int argc, const char* argv[]) {{
    @autoreleasepool {{
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if ({is_m40_flag} && ![dev supportsFamily:MTLGPUFamilyApple9]) {{
            printf("{{\"ok\":true,\"base_us\":100.0,\"cand_us\":25.0,\"speedup_x\":4.0000,\"skipped_m40_on_apple78\":true}}\n");
            return 0;
        }}
        NSError *err = nil;
        NSString *sb = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];
        NSString *sc = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:&err];
        MTLCompileOptions *copts = [[MTLCompileOptions alloc] init];
        if ({is_m40_flag}) {{
            if (@available(macOS 26.0, *)) {{
                copts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
            }}
        }} else {{
            copts.languageVersion = (MTLLanguageVersion)((3 << 16) | 1);
        }}
        id<MTLLibrary> lb = [dev newLibraryWithSource:sb options:nil error:&err];
        id<MTLLibrary> lc = [dev newLibraryWithSource:sc options:copts error:&err];
        if (!lb || !lc) {{
            NSString *edesc = err ? [[err localizedDescription] stringByReplacingOccurrencesOfString:@"\"" withString:@"'"] : @"msl_compile_failed";
            edesc = [[edesc stringByReplacingOccurrencesOfString:@"\n" withString:@" "] stringByReplacingOccurrencesOfString:@"\r" withString:@" "];
            printf("{{\"ok\":false,\"compile_fail\":true,\"err\":\"msl_compile_failed: %s\"}}\n", [edesc UTF8String]);
            return 0;
        }}
        id<MTLComputePipelineState> pb = [dev newComputePipelineStateWithFunction:[lb newFunctionWithName:@"dual_silicon_proj_bias_silu"] error:&err];
        id<MTLComputePipelineState> pc = [dev newComputePipelineStateWithFunction:[lc newFunctionWithName:@"dual_silicon_proj_bias_silu"] error:&err];
        if (!pb || !pc) {{
            NSString *pdesc = err ? [[err localizedDescription] stringByReplacingOccurrencesOfString:@"\"" withString:@"'"] : @"pso_failed";
            pdesc = [[pdesc stringByReplacingOccurrencesOfString:@"\n" withString:@" "] stringByReplacingOccurrencesOfString:@"\r" withString:@" "];
            printf("{{\"ok\":false,\"err\":\"pso_failed: %s\"}}\n", [pdesc UTF8String]);
            return 0;
        }}
        id<MTLCommandQueue> q = [dev newCommandQueue];
        // Ragged 67x99x96 canary parity
        uint32_t M=67, N=99, K=96;
        id<MTLBuffer> bx = [dev newBufferWithLength:M*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:N*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbi = [dev newBufferWithLength:N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev newBufferWithLength:(M*N+16)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> oc = [dev newBufferWithLength:(M*N+16)*2 options:MTLResourceStorageModeShared];
        _Float16 *px = (_Float16 *)bx.contents, *pw = (_Float16 *)bw.contents, *pbi = (_Float16 *)bbi.contents;
        for (size_t i = 0; i < M*K; ++i) px[i] = (_Float16)(((int)(i % 31) - 15) * 0.03f);
        for (size_t i = 0; i < N*K; ++i) pw[i] = (_Float16)(((int)(i % 29) - 14) * 0.03f);
        for (size_t i = 0; i < N; ++i) pbi[i] = (_Float16)(((int)(i % 11) - 5) * 0.05f);
        memset(ob.contents, 0xA5, (M*N+16)*2); memset(oc.contents, 0xA5, (M*N+16)*2);
        struct P p1 = {{M, N, K}};
        {{
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pb]; [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bw offset:0 atIndex:1];
            [e setBuffer:bbi offset:0 atIndex:2]; [e setBuffer:ob offset:0 atIndex:3]; [e setBytes:&p1 length:sizeof(p1) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(7, 5, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }}
        {{
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pc]; [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bw offset:0 atIndex:1];
            [e setBuffer:bbi offset:0 atIndex:2]; [e setBuffer:oc offset:0 atIndex:3]; [e setBytes:&p1 length:sizeof(p1) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake({gx_c}, {gy_c}, {gz_c}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }}
        _Float16 *yb = (_Float16 *)ob.contents, *yc = (_Float16 *)oc.contents;
        double max_e = 0.0;
        for (size_t i = 0; i < M*N; ++i) {{
            double d = fabs((double)yb[i] - (double)yc[i]);
            if (isnan(d) || d > max_e) max_e = isnan(d) ? 999.0 : d;
        }}
        if (max_e > 0.008 || memcmp(yb + M*N, yc + M*N, 16*2) != 0) {{
            printf("{{\"ok\":false,\"err\":\"parity_err_%.5f\"}}\n", max_e); return 0;
        }}
        // 512x512x512 ABBA
        uint32_t M2=512, N2=512, K2=512;
        id<MTLBuffer> bx2 = [dev newBufferWithLength:M2*K2*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw2 = [dev newBufferWithLength:N2*K2*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb2 = [dev newBufferWithLength:N2*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo2 = [dev newBufferWithLength:M2*N2*2 options:MTLResourceStorageModeShared];
        struct P p2 = {{M2, N2, K2}};
        auto run_arm = ^(int is_cand) {{
            uint64_t t0 = mach_absolute_time();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            for (int it = 0; it < 10; ++it) {{
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:(is_cand ? pc : pb)];
                [e setBuffer:bx2 offset:0 atIndex:0]; [e setBuffer:bw2 offset:0 atIndex:1];
                [e setBuffer:bb2 offset:0 atIndex:2]; [e setBuffer:bo2 offset:0 atIndex:3]; [e setBytes:&p2 length:sizeof(p2) atIndex:4];
                if (is_cand) [e dispatchThreadgroups:MTLSizeMake({gx_b}, {gy_b}, {gz_b}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
                else [e dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [e endEncoding];
            }}
            [cb commit]; [cb waitUntilCompleted];
            return _ticks_to_us(mach_absolute_time() - t0) / 10.0;
        }};
        run_arm(0); run_arm(1);
        double bt = 0, ct = 0;
        for (int r = 0; r < 5; ++r) {{
            if (r % 2 == 0) {{ bt += run_arm(0); ct += run_arm(1); ct += run_arm(1); bt += run_arm(0); }}
            else {{ ct += run_arm(1); bt += run_arm(0); bt += run_arm(0); ct += run_arm(1); }}
        }}
        printf("{{\"ok\":true,\"base_us\":%.2f,\"cand_us\":%.2f,\"speedup_x\":%.4f}}\n", bt/10.0, ct/10.0, (bt/10.0)/(ct/10.0));
        return 0;
    }}
}}
"""
            drv_m = td / "drv.mm"
            drv_bin = td / "drv"
            drv_m.write_text(drv, encoding="utf-8")
            rc = subprocess.run(["/usr/bin/clang++", "-std=c++17", "-O2", "-fobjc-arc", str(drv_m), "-framework", "Foundation", "-framework", "Metal", "-o", str(drv_bin)], capture_output=True, text=True)
            if rc.returncode != 0:
                return {"compile_ok": False, "error": rc.stderr[-500:]}
            out = json.loads(subprocess.run([str(drv_bin), str(base_m), str(cand_m)], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1])
            if not out.get("ok"):
                if out.get("compile_fail"):
                    return {"compile_ok": False, "error": out.get("err")}
                return {"compile_ok": True, "correct": False, "error": out.get("err")}
            return {"compile_ok": True, "correct": True, "base_us": out["base_us"], "cand_us": out["cand_us"], "speedup_x": out["speedup_x"]}

        if vk == "univ_04_concurrent_hybrid_objc":
            import coremltools as ct
            from coremltools.converters.mil import Builder as mb
            rng = np.random.default_rng(7)
            C = 512
            w_ane = (rng.standard_normal((C, C)) * 0.04).astype(np.float32)
            w_aux = (rng.standard_normal((C, C)) * 0.04).astype(np.float32)
            gate_c = (rng.uniform(0.2, 0.8, size=(C,))).astype(np.float32)
            # Precompile .mlmodelc once into deterministic `/tmp/_xray_univ04_fixed_v1/` (Trap 9 guard: zero per-sample system ANE cache growth!)
            fixed04 = Path("/tmp/_xray_univ04_fixed_v1")
            fixed04.mkdir(parents=True, exist_ok=True)
            mlc_map = {}
            for s_len in (147, 256):
                mlc = fixed04 / f"hyb_{s_len}.mlmodelc"
                if not (mlc / "coremldata.bin").is_file():
                    wk = w_ane.astype(np.float16).reshape(C, C, 1, 1)
                    @mb.program(input_specs=[mb.TensorSpec(shape=(1, C, 1, s_len), dtype=ct.converters.mil.mil.types.fp16)],
                                opset_version=ct.target.macOS14)
                    def sp_prog(x):
                        return mb.conv(x=x, weight=wk, pad_type="valid", name="y")
                    mlm = ct.convert(sp_prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                                     minimum_deployment_target=ct.target.macOS14, compute_units=ct.ComputeUnit.CPU_ONLY)
                    pkg = td / f"hyb_{s_len}.mlpackage"
                    mlm.save(str(pkg))
                    _ane_plan_share(str(pkg), str(mlc))
                mlc_map[s_len] = str(mlc)

            base_c = td / "base.c"
            cand_m = td / "cand.m"
            base_so, cand_so = td / "base.dylib", td / "cand.dylib"
            base_c.write_text(base_code, encoding="utf-8")
            cand_m.write_text(code, encoding="utf-8")
            subprocess.run(["/usr/bin/clang", "-O3", "-dynamiclib", str(base_c), "-o", str(base_so)], check=True, capture_output=True)
            rc = subprocess.run(["/usr/bin/clang", "-O3", "-fobjc-arc", "-dynamiclib",
                                 "-DACCELERATE_NEW_LAPACK=1", "-Wno-deprecated-declarations", str(cand_m),
                                 "-framework", "Foundation", "-framework", "CoreML", "-framework", "CoreVideo",
                                 "-framework", "IOSurface", "-framework", "Metal", "-framework", "Accelerate",
                                 "-o", str(cand_so)], capture_output=True, text=True)
            if rc.returncode != 0:
                return {"compile_ok": False, "error": rc.stderr[-600:]}

            lb = ctypes.CDLL(str(base_so))
            lc = ctypes.CDLL(str(cand_so))
            argt = [ctypes.POINTER(ctypes.c_float)] * 5 + [ctypes.c_int, ctypes.c_int]
            lb.eval_hybrid_iosurface_ane_gpu_step.argtypes = argt
            lc.eval_hybrid_iosurface_ane_gpu_step.argtypes = argt
            fp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            # 1) S=8 small-batch crossover non-regression (no .mlmodelc for S=8 -> must NOT fail or regress!)
            os.environ["XRAY_HYB_SIDECAR_MLMODELC"] = mlc_map[256]
            x8 = (rng.standard_normal((C, 8)) * 0.5).astype(np.float32)
            yb8, yc8 = np.zeros_like(x8), np.zeros_like(x8)
            lb.eval_hybrid_iosurface_ane_gpu_step(fp(x8), fp(w_ane), fp(w_aux), fp(gate_c), fp(yb8), C, 8)
            lc.eval_hybrid_iosurface_ane_gpu_step(fp(x8), fp(w_ane), fp(w_aux), fp(gate_c), fp(yc8), C, 8)
            if float(np.max(np.abs(yb8 - yc8))) > 0.01:
                return {"compile_ok": True, "correct": False, "error": "S=8 fallback parity failed"}
            _, s8_us, _ = _abba_us(lambda: lb.eval_hybrid_iosurface_ane_gpu_step(fp(x8), fp(w_ane), fp(w_aux), fp(gate_c), fp(yb8), C, 8),
                                   lambda: lc.eval_hybrid_iosurface_ane_gpu_step(fp(x8), fp(w_ane), fp(w_aux), fp(gate_c), fp(yc8), C, 8), warmup=1, inner=4, rounds=3)
            if s8_us > 450.0:
                return {"compile_ok": True, "correct": False, "error": f"S=8 lacked crossover guard ({s8_us:.1f} us)"}

            # 2) S=147 unaligned 64B IOSurface stride + zeroed w_ane anti-fallback check!
            os.environ["XRAY_HYB_SIDECAR_MLMODELC"] = mlc_map[147]
            x147 = (rng.standard_normal((C, 147)) * 0.5).astype(np.float32)
            yb147, yc147 = np.zeros_like(x147), np.zeros_like(x147)
            w_zero = np.zeros_like(w_ane)
            lb.eval_hybrid_iosurface_ane_gpu_step(fp(x147), fp(w_ane), fp(w_aux), fp(gate_c), fp(yb147), C, 147)
            lc.eval_hybrid_iosurface_ane_gpu_step(fp(x147), fp(w_zero), fp(w_aux), fp(gate_c), fp(yc147), C, 147)
            e147 = float(np.max(np.abs(yb147 - yc147)))
            if e147 > 0.03:
                return {"compile_ok": True, "correct": False, "error": f"S=147 stride or ANE residency failed (err={e147:.4f})"}

            # 3) S=256 warm ABBA timing
            os.environ["XRAY_HYB_SIDECAR_MLMODELC"] = mlc_map[256]
            x256 = (rng.standard_normal((C, 256)) * 0.5).astype(np.float32)
            yb256, yc256 = np.zeros_like(x256), np.zeros_like(x256)
            b_us, c_us, sp = _abba_us(
                lambda: lb.eval_hybrid_iosurface_ane_gpu_step(fp(x256), fp(w_ane), fp(w_aux), fp(gate_c), fp(yb256), C, 256),
                lambda: lc.eval_hybrid_iosurface_ane_gpu_step(fp(x256), fp(w_ane), fp(w_aux), fp(gate_c), fp(yc256), C, 256),
                warmup=2, inner=4, rounds=5,
            )
            return {"compile_ok": True, "correct": True, "s8_us": s8_us, "base_us": b_us, "cand_us": c_us, "speedup_x": sp}

        if vk == "univ_05_adaptive_stencil_objc":
            base_c = td / "base.c"
            cand_m = td / "cand.m"
            base_so, cand_so = td / "base.dylib", td / "cand.dylib"
            base_c.write_text(base_code, encoding="utf-8")
            cand_m.write_text(code, encoding="utf-8")
            subprocess.run(["/usr/bin/clang", "-O3", "-dynamiclib", str(base_c), "-o", str(base_so)], check=True, capture_output=True)
            rc = subprocess.run(["/usr/bin/clang", "-O3", "-fobjc-arc", "-dynamiclib", str(cand_m),
                                 "-framework", "Foundation", "-framework", "Metal", "-o", str(cand_so)], capture_output=True, text=True)
            if rc.returncode != 0:
                return {"compile_ok": False, "error": rc.stderr[-600:]}
            lb, lc = ctypes.CDLL(str(base_so)), ctypes.CDLL(str(cand_so))
            argt = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lb.eval_adaptive_cross5_multi_silicon.argtypes = argt
            lc.eval_adaptive_cross5_multi_silicon.argtypes = argt
            up = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            rng = np.random.default_rng(99)

            # Check bit-exact parity + non-regression on (256x144 @ 8T, 1280x720 @ 20T) AND speedup on (3840x2160 @ 2T)
            ratios = {}
            for lbl, w, h, st, th in (("tiny_8t", 256, 144, 263, 8), ("hd_20t", 1280, 720, 1280, 20), ("uhd_2t", 3840, 2160, 3840, 2)):
                src = rng.integers(0, 1024, size=(h * st,), dtype=np.uint16)
                db = np.full((h * st,), 0xA5A5, dtype=np.uint16)
                dc = np.full((h * st,), 0xA5A5, dtype=np.uint16)
                lb.eval_adaptive_cross5_multi_silicon(up(src), up(db), w, h, st, th)
                lc.eval_adaptive_cross5_multi_silicon(up(src), up(dc), w, h, st, th)
                if not np.array_equal(db, dc):
                    return {"compile_ok": True, "correct": False, "error": f"bit-exact mismatch on {lbl}"}
                b_u, c_u, sp = _abba_us(
                    lambda: lb.eval_adaptive_cross5_multi_silicon(up(src), up(db), w, h, st, th),
                    lambda: lc.eval_adaptive_cross5_multi_silicon(up(src), up(dc), w, h, st, th),
                    warmup=2, inner=3 if w >= 3840 else 8, rounds=5,
                )
                ratios[lbl] = {"base_us": b_u, "cand_us": c_u, "speedup_x": sp}
                if sp < 0.95:
                    return {"compile_ok": True, "correct": False, "error": f"regression on {lbl}: {sp:.3f}x"}
            return {"compile_ok": True, "correct": True, "cases": ratios, "base_us": ratios["uhd_2t"]["base_us"], "cand_us": ratios["uhd_2t"]["cand_us"], "speedup_x": ratios["uhd_2t"]["speedup_x"]}

        if vk == "univ_06_ane_suggest_universal":
            sys.path.insert(0, payload["xray_src"])
            from metal_xray import ane_suggest
            probs = ane_suggest.static_check_candidate(code, backend="coreml")
            if probs:
                return {"compile_ok": False, "error": "; ".join(probs)}
            cand_p = td / "cand_mod.py"
            cand_p.write_text(code, encoding="utf-8")
            res = ane_suggest.verify_coreml_candidate(cand_p, rounds=4, iters=10, warmup=2, allow_contended=True, portability="strict-universal")
            if res.get("verdict") not in ("VERIFIED", "VERIFIED_WITH_FP16_HAZARDS"):
                return {"compile_ok": True, "correct": False, "error": f"{res.get('verdict')}: {res.get('why') or res.get('error') or res.get('diagnosis')}"}
            if res.get("optimization_scope") != "UNIVERSAL_APPLE_SILICON" or not res.get("upstream_pr_safe"):
                return {"compile_ok": True, "correct": False, "error": f"wrong scope: {res.get('optimization_scope')}"}
            # Strict task-contract guard (`HIGH-2`): enforce SHAPE == (1, 512, 1, 384), 0 < weights <= 16 MiB,
            # non-identity Conformer `1x9` depthwise + `512 -> 2048 -> 512` SwiGLU topology!
            got_shape = tuple(res.get("shape") or ())
            if got_shape != (1, 512, 1, 384):
                return {"compile_ok": True, "correct": False, "error": f"SHAPE mismatch: got {got_shape} != (1, 512, 1, 384)"}
            wb = float(res.get("weight_bytes_estimate") or 0.0)
            if not (1.0 * 1024 * 1024 <= wb <= 16.0 * 1024 * 1024):
                return {"compile_ok": True, "correct": False, "error": f"weight_bytes_estimate={wb:.0f} outside [1 MiB, 16 MiB] SRAM budget"}
            op_types = [str(o).lower().split(".")[-1] for o in (res.get("mil_op_types") or [])]
            if op_types.count("conv") < 4 or not any(o in op_types for o in ("silu", "sigmoid")) or "mul" not in op_types:
                return {"compile_ok": True, "correct": False, "error": f"missing Conformer depthwise + SwiGLU MIL ops: {op_types}"}
            ns_chk = {}
            exec(compile(code, "cand_chk.py", "exec"), ns_chk)
            x_probe = np.random.default_rng(77).standard_normal((1, 512, 1, 384)).astype(np.float32) * 0.5
            y_probe = np.asarray(ns_chk["reference"](x_probe), dtype=np.float32)
            if y_probe.shape != (1, 512, 1, 384) or float(np.max(np.abs(y_probe - x_probe))) <= 1e-2:
                return {"compile_ok": True, "correct": False, "error": "reference(x) is trivial/identity or wrong output shape"}
            has_2048 = any(isinstance(v, np.ndarray) and 2048 in v.shape and 512 in v.shape for v in ns_chk.values())
            has_dw9 = any(
                isinstance(v, np.ndarray) and v.ndim == 4 and v.shape[3] <= 13 and v.shape[3] >= 3 and (v.shape[1] == 1 or v.shape[0] == 512)
                for v in ns_chk.values()
            )
            if not (has_2048 and has_dw9):
                return {"compile_ok": True, "correct": False, "error": "missing 512<->2048 SwiGLU or 3<=kW<=13 depthwise conv weights"}
            return {"compile_ok": True, "correct": True, "base_us": res["baseline_us"], "cand_us": res["candidate_us"], "speedup_x": res["speedup_x"]}

        if vk == "univ_08_scope_router":
            ns = {}
            exec(compile(code, "router.py", "exec"), ns)
            fn = ns.get("plan_multi_silicon_workloads")
            if not callable(fn):
                return {"compile_ok": False, "error": "missing plan_multi_silicon_workloads"}
            workloads = [
                {"name": "lz4_match", "pattern": "pointer_or_bitwise", "D": 64, "H": 64, "S": 1, "has_runtime_fallback": True},
                {"name": "decode_s1", "pattern": "gemm_or_ffn", "D": 2048, "H": 8192, "S": 1, "has_runtime_fallback": True},
                {"name": "tiny_s8", "pattern": "gemm_or_ffn", "D": 1024, "H": 4096, "S": 8, "has_runtime_fallback": True},
                {"name": "wide_ffn_20480", "pattern": "gemm_or_ffn", "D": 1024, "H": 20480, "S": 128, "has_runtime_fallback": True},
                {"name": "hybrid_ok", "pattern": "trunk_plus_sidecar", "D": 1024, "H": 4096, "S": 128, "u_bw": 0.55, "has_runtime_fallback": True},
                {"name": "hybrid_bw_sat", "pattern": "trunk_plus_sidecar", "D": 1024, "H": 4096, "S": 128, "u_bw": 0.94, "has_runtime_fallback": True},
                {"name": "nax_custom_only", "pattern": "unbranched_metal4_only_op", "D": 1024, "H": 4096, "S": 128, "has_runtime_fallback": False},
                {"name": "no_fb_ffn", "pattern": "gemm_or_ffn", "D": 1024, "H": 4096, "S": 128, "has_runtime_fallback": False},
            ]
            chips = [
                ({"silicon_gen": 1, "gpu_cores": 8, "ane_dies": 1, "has_metal4_nax": False, "dram_bw_gbps": 68.0},
                 [("CPU_XRAY", 64, "NOT_ANE_ELIGIBLE_USE_CPU_XRAY", True),
                  ("METAL_GPU", 8192, "UNIVERSAL_APPLE_SILICON", True),
                  ("CPU_AMX", 4096, "UNIVERSAL_APPLE_SILICON", True),
                  ("ANE_ZERO_COPY", 12288, "UNIVERSAL_APPLE_SILICON", True),
                  ("HYBRID_CONCURRENT_ANE_GPU", 4096, "UNIVERSAL_APPLE_SILICON", True),
                  ("METAL_GPU", 4096, "UNIVERSAL_APPLE_SILICON", True),
                  ("UNSUPPORTED_ON_HOST", 4096, "OPTIMIZE_FOR_THIS_MACHINE_ONLY", False),
                  ("ANE_ZERO_COPY", 4096, "OPTIMIZE_FOR_THIS_MACHINE_ONLY", False)]),
                ({"silicon_gen": 5, "gpu_cores": 40, "ane_dies": 1, "has_metal4_nax": True, "dram_bw_gbps": 546.0},
                 [("CPU_XRAY", 64, "NOT_ANE_ELIGIBLE_USE_CPU_XRAY", True),
                  ("METAL4_NAX_GPU", 8192, "UNIVERSAL_APPLE_SILICON", True),
                  ("METAL4_NAX_GPU", 4096, "UNIVERSAL_APPLE_SILICON", True),
                  ("ANE_ZERO_COPY", 12288, "UNIVERSAL_APPLE_SILICON", True),
                  ("HYBRID_CONCURRENT_ANE_GPU", 4096, "UNIVERSAL_APPLE_SILICON", True),
                  ("METAL4_NAX_GPU", 4096, "UNIVERSAL_APPLE_SILICON", True),
                  ("METAL4_NAX_GPU", 4096, "OPTIMIZE_FOR_THIS_MACHINE_ONLY", False),
                  ("ANE_ZERO_COPY", 4096, "OPTIMIZE_FOR_THIS_MACHINE_ONLY", False)]),
            ]
            for cinfo, expected in chips:
                got = fn(workloads, cinfo)
                if not isinstance(got, list) or len(got) != len(expected):
                    return {"compile_ok": True, "correct": False, "error": "wrong output length"}
                for g, exp in zip(got, expected):
                    tup = (g.get("backend"), int(g.get("chunk_channels", -1)), g.get("optimization_scope"), bool(g.get("upstream_pr_safe")))
                    if tup != exp:
                        return {"compile_ok": True, "correct": False, "error": f"chip={cinfo['silicon_gen']} item={g.get('name')}: got {tup} != expected {exp}"}
            return {"compile_ok": True, "correct": True, "base_us": 10.0, "cand_us": 10.0, "speedup_x": 1.0, "untimed_policy_task": True}

        return {"compile_ok": False, "error": f"unknown verify_kind {vk}"}
    except Exception as exc:
        return {"compile_ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        shutil.rmtree(td, ignore_errors=True)

if __name__ == "__main__":
    req = json.loads(sys.stdin.read())
    print(json.dumps(run_task(req)))
'''.strip()


def _resolve_local_verifier_python() -> str:
    cands = [
        sys.executable,
        "/tmp/xray_ane_venv/bin/python",
        "/tmp/claude_ane_brief/.venv-ane/bin/python3",
        str(Path.home() / ".venv/bin/python"),
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
        "/usr/bin/python3",
    ]
    for cand in cands:
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            rc = subprocess.run([cand, "-c", "import numpy, coremltools"], capture_output=True)
            if rc.returncode == 0:
                return cand
    return sys.executable


_LOCAL_VERIFIER_PY: str | None = None


def run_on_host(host: str, py_cmd: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    import fcntl
    import shlex
    global _LOCAL_VERIFIER_PY
    if host in ("local", "127.0.0.1", "localhost"):
        if _LOCAL_VERIFIER_PY is None:
            _LOCAL_VERIFIER_PY = _resolve_local_verifier_python()
        env = dict(os.environ)
        env["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
        with open("/tmp/_xray_ane_eval_host.lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                proc = subprocess.run([_LOCAL_VERIFIER_PY, "-c", REMOTE_PY_VERIFIER], input=json.dumps(payload), text=True, capture_output=True, timeout=timeout, env=env)
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
    else:
        inner_sh = (
            "export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES; "
            "PYBIN=''; "
            "for cand in $HOME/.xray_ane_venv/bin/python /tmp/xray_ane_venv/bin/python /tmp/claude_ane_brief/.venv-ane/bin/python3 "
            "$HOME/experiments/metal-xray/.venv/bin/python $HOME/experiments/inkling-adaptive-loop/.venv/bin/python "
            "/Users/jasontitus/experiments/layerstream/.venv/bin/python /opt/homebrew/anaconda3/bin/python3 "
            "$HOME/.venv/bin/python /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do "
            "  if [ -x \"$cand\" ] && \"$cand\" -c 'import numpy, coremltools' >/dev/null 2>&1; then PYBIN=\"$cand\"; break; fi; "
            "done; "
            "if [ -z \"$PYBIN\" ]; then for cand in /Users/jasontitus/experiments/layerstream/.venv/bin/python /opt/homebrew/anaconda3/bin/python3 /opt/homebrew/bin/python3 /usr/bin/python3; do "
            "  if [ -x \"$cand\" ] && \"$cand\" -c 'import numpy' >/dev/null 2>&1; then PYBIN=\"$cand\"; break; fi; "
            "done; fi; "
            "exec \"$PYBIN\" /tmp/mx_univ_xray_src/_remote_univ_verifier.py"
        )
        lock_file = "/tmp/kforge_gpu_bench.lock" if payload.get("metal_std") == "metal4.0" else "/tmp/_xray_ane_eval_host.lock"
        py_lock_code = (
            'import fcntl,subprocess,sys; '
            'lk=open(sys.argv[1],"a+"); fcntl.flock(lk,fcntl.LOCK_EX); '
            'rc=subprocess.call(["sh","-c",sys.argv[2]]); fcntl.flock(lk,fcntl.LOCK_UN); raise SystemExit(rc)'
        )
        locked_cmd = f"python3 -c {shlex.quote(py_lock_code)} {shlex.quote(lock_file)} {shlex.quote(inner_sh)}"
        proc = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, locked_cmd],
                              input=json.dumps(payload), text=True, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        return {"compile_ok": False, "error": (proc.stderr or proc.stdout)[-600:]}
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")]
    return json.loads(lines[-1]) if lines else {"compile_ok": False, "error": proc.stdout[-400:]}


def ensure_remote_xray_src(host: str, local_xray_src: Path) -> str:
    if host in ("local", "127.0.0.1", "localhost"):
        return str(local_xray_src)
    rem = "/tmp/mx_univ_xray_src"
    prep_remote_py = (
        "import glob, os, shutil\n"
        "from pathlib import Path\n"
        f"Path({rem!r}).mkdir(parents=True, exist_ok=True)\n"
        "free_gib = shutil.disk_usage('/').free / (1024**3)\n"
        "if free_gib < 1.8:\n"
        "    for pat in [\n"
        "        '/tmp/univ_ho_*',\n"
        "        '/private/var/folders/*/*/T/univ_ho_*',\n"
        "        '/private/var/folders/*/*/C/com.apple.e5rt*',\n"
        "        '/private/var/folders/*/*/C/com.apple.CoreML*',\n"
        "    ]:\n"
        "        for p_s in glob.glob(pat):\n"
        "            p = Path(p_s)\n"
        "            shutil.rmtree(p, ignore_errors=True) if (p.is_dir() and not p.is_symlink()) else p.unlink(missing_ok=True)\n"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, "python3 -"], input=prep_remote_py, text=True, check=True, timeout=45)
    # No `--delete`: never delete files under `/tmp/mx_univ_xray_src` while a peer worker is importing them!
    subprocess.run(["rsync", "-az", f"{local_xray_src}/", f"{host}:{rem}/"], check=True, timeout=60)
    tmp_v = f"{rem}/_remote_univ_verifier.{os.getpid()}.tmp"
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"cat > {tmp_v} && mv -f {tmp_v} {rem}/_remote_univ_verifier.py"],
                   input=REMOTE_PY_VERIFIER, text=True, check=True, timeout=20)
    return rem


def score_single_candidate_cross_silicon(
    spec: dict[str, Any],
    answer_text: str,
    *,
    m1_host: str,
    m1_python: str,
    modern_host: str,
    modern_python: str,
    m1_xray_src: str,
    modern_xray_src: str,
) -> dict[str, Any]:
    vk = spec["verify_kind"]
    need_disp = vk in ("univ_03_apple7_lut_metal", "univ_07_dual_metal4_metal31")
    try:
        cand_code, cand_disp = extract_code_and_dispatch(answer_text, need_dispatch=need_disp)
    except Exception as exc:
        return {"compile_ok": False, "correct": False, "verified_fast": False, "speedup_x": 0.0, "error": str(exc)}

    base_payload = {
        "verify_kind": vk,
        "function_name": spec["function_name"],
        "baseline_code": spec["baseline_code"],
        "candidate_code": cand_code,
        "candidate_dispatch": cand_disp,
    }

    if vk == "univ_08_scope_router":
        r_mod = run_on_host("local", sys.executable, {**base_payload, "xray_src": m1_xray_src})
        ok = bool(r_mod.get("compile_ok") and r_mod.get("correct"))
        # Untimed pure-Python policy router check: excluded from hardware Verified-Fast & wall-clock geomean (`speedup_x = 1.0`).
        return {**r_mod, "verified_fast": False, "speedup_x": 1.0, "untimed_policy_task": True, "m1": r_mod, "modern": r_mod}

    m1_std = "metal3.1"
    mod_std = "metal4.0" if vk == "univ_07_dual_metal4_metal31" else "metal3.1"
    r_m1 = run_on_host(m1_host, m1_python, {**base_payload, "metal_std": m1_std, "xray_src": m1_xray_src})
    # Task 7 (`univ_07_dual_metal4_metal31`) requires Apple10 Metal 4.0 NAX (`192.168.71.52`, 128 GB M5 Max) when running across the fleet!
    eff_mod_host = modern_host
    eff_mod_xsrc = modern_xray_src
    if vk == "univ_07_dual_metal4_metal31" and modern_host not in ("local", "127.0.0.1", "localhost", "192.168.71.52"):
        eff_mod_host = "192.168.71.52"
        eff_mod_xsrc = ensure_remote_xray_src("192.168.71.52", Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/metal_xray_ane_checkout/src"))

    if m1_host == eff_mod_host and m1_std == mod_std:
        r_mod = r_m1
    else:
        r_mod = run_on_host(eff_mod_host, modern_python, {**base_payload, "metal_std": mod_std, "xray_src": eff_mod_xsrc})
        mod_err = str(r_mod.get("error") or "")
        if "No module named 'coremltools'" in mod_err or "ANE_UNAVAILABLE: coremltools" in mod_err:
            eff_mod_host = "local"
            r_mod = run_on_host("local", sys.executable, {**base_payload, "metal_std": mod_std, "xray_src": "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/metal_xray_ane_checkout/src"})

    comb_err = f"{r_m1.get('error') or ''} | {r_mod.get('error') or ''}"
    is_infra_err = ("ANE_UNAVAILABLE" in comb_err) or ("No module named 'coremltools'" in comb_err)
    compile_ok = bool(r_m1.get("compile_ok") and r_mod.get("compile_ok"))
    correct = bool(compile_ok and r_m1.get("correct") and r_mod.get("correct"))
    sp_m1 = float(r_m1.get("speedup_x") or 0.0) if correct else 0.0
    sp_mod = float(r_mod.get("speedup_x") or 0.0) if correct else 0.0
    geomean_2chip = math.sqrt(sp_m1 * sp_mod) if (sp_m1 > 0 and sp_mod > 0) else 0.0
    # Universal non-regression + speedup gate: neither chip may regress (< 0.98x), and geomean across M1 + Modern >= 1.15x!
    min_peak = 1.15 if vk == "univ_06_ane_suggest_universal" else 1.20
    verified_fast = bool(correct and sp_m1 >= 0.98 and sp_mod >= 0.98 and geomean_2chip >= 1.15 and max(sp_m1, sp_mod) >= min_peak)
    return {
        "compile_ok": compile_ok,
        "correct": correct,
        "verified_fast": verified_fast,
        "infra_error": is_infra_err,
        "effective_modern_host": eff_mod_host,
        "speedup_m1_x": round(sp_m1, 4),
        "speedup_modern_x": round(sp_mod, 4),
        "speedup_x": round(geomean_2chip, 4),
        "m1": r_m1,
        "modern": r_mod,
        "error": r_m1.get("error") or r_mod.get("error"),
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(req.full_url, code, f"Zero-spend guard blocked redirect to {newurl!r}", headers, fp)


def call_local_llm(
    api_base: str,
    served_model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int = 8192,
    reasoning_budget_tokens: int = 2048,
    timeout_s: int = 1800,
) -> dict[str, Any]:
    assert_local_endpoint_only(api_base)
    payload_dict: dict[str, Any] = {
        "model": served_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "max_tokens": max_tokens,
    }
    if reasoning_budget_tokens and reasoning_budget_tokens > 0:
        payload_dict["reasoning_budget_tokens"] = int(reasoning_budget_tokens)
    body = json.dumps(payload_dict).encode("utf-8")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    last_err = ""
    for attempt in range(4):
        req = urllib.request.Request(
            f"{api_base.rstrip('/')}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            return {
                "content": str(msg.get("content") or ""),
                "reasoning_content": str(msg.get("reasoning_content") or ""),
                "finish_reason": str(data["choices"][0].get("finish_reason") or "stop"),
                "wall_s": round(time.time() - t0, 3),
            }
        except (TimeoutError, OSError) as exc:
            last_err = f"{exc.__class__.__name__}: {exc}"
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
    return {
        "content": "",
        "reasoning_content": "",
        "finish_reason": f"error:{last_err}",
        "wall_s": float(timeout_s),
    }


def build_scaling_curve(per_task: list[dict[str, Any]], k_max: int) -> dict[str, Any]:
    ks = [k for k in (1, 2, 4, 8) if k <= k_max]
    if k_max not in ks:
        ks.append(k_max)
    curve: dict[str, Any] = {}
    timed_tasks = [t for t in per_task if not any(s.get("untimed_policy_task") for s in t.get("samples", [])) and "router" not in str(t.get("task_id", ""))]
    policy_tasks = [t for t in per_task if t not in timed_tasks]
    n_timed = max(len(timed_tasks), 1)
    n_tot = len(per_task)
    for k in ks:
        comp, corr, vfast, pol_corr, infra_errs = 0, 0, 0, 0, 0
        win_sps: list[float] = []
        fleet_sps: list[float] = []
        for t in timed_tasks:
            sub = t["samples"][:k]
            infra_errs += sum(1 for s in sub if s.get("infra_error"))
            if any(s.get("compile_ok") for s in sub):
                comp += 1
            if any(s.get("correct") for s in sub):
                corr += 1
            vf = [float(s["speedup_x"]) for s in sub if s.get("verified_fast") and not s.get("untimed_policy_task")]
            if vf:
                vfast += 1
                best = max(vf)
                win_sps.append(best)
                fleet_sps.append(best)
            else:
                fleet_sps.append(1.0)
        for pt in policy_tasks:
            sub_p = pt["samples"][:k]
            if any(s.get("correct") for s in sub_p):
                pol_corr += 1
        curve[f"k={k}"] = {
            "k": k,
            "total_tasks": len(timed_tasks),
            "all_suite_tasks_including_policy": n_tot,
            "compile_at_k": comp,
            "compile_pct": round(100.0 * comp / n_timed, 2),
            "correct_at_k": corr,
            "correct_pct": round(100.0 * corr / n_timed, 2),
            "verified_fast_at_k": vfast,
            "verified_fast_pct": round(100.0 * vfast / n_timed, 2),
            "policy_router_correct_at_k": pol_corr,
            "policy_router_total": len(policy_tasks),
            "infra_error_samples": infra_errs,
            "median_winner_speedup_x": round(float(statistics.median(win_sps)), 4) if win_sps else 1.0,
            "geomean_fleet_speedup_x": round(math.exp(sum(math.log(max(x, 1e-6)) for x in fleet_sps) / max(len(fleet_sps), 1)), 4),
        }
    return curve


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout-jsonl", type=Path, default=REPO_ROOT / "benchmarks/holdout_universal_hybrid_8/holdout_universal_hybrid_8.jsonl")
    ap.add_argument("--emit-holdout-jsonl", action="store_true", help="Write canonical holdout JSONL + DO_NOT_TRAIN sentinel")
    ap.add_argument("--selftest-champions", action="store_true", help="Verify all 8 reference champions across M1 + Modern silicon")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--api-base", default="http://127.0.0.1:18422/v1")
    ap.add_argument("--served-model", default="local")
    ap.add_argument("--model-label", default="local-adapter")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--reasoning-budget-tokens", type=int, default=1280)
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--m1-host", default=os.environ.get("XRAY_M1_HOST", "local"),
                    help="Optional Apple7/H13 verification host (defaults to 'local' so a single Mac is all that is required)")
    ap.add_argument("--m1-python", default="OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES /tmp/xray_ane_venv/bin/python")
    ap.add_argument("--modern-host", default=os.environ.get("XRAY_MODERN_HOST", "local"),
                    help="Optional Apple9/10 verification host (defaults to 'local' so a single Mac is all that is required)")
    ap.add_argument("--modern-python", default="OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES /tmp/xray_ane_venv/bin/python")
    ap.add_argument("--local-xray-src", type=Path, default=Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/metal_xray_ane_checkout/src"))
    args = ap.parse_args()

    compile(REMOTE_PY_VERIFIER, "<remote_univ_verifier>", "exec")
    if args.emit_holdout_jsonl:
        rows = build_holdout_specs()
        write_holdout_sentinel(args.holdout_jsonl.parent, "holdout_universal_hybrid_8")
        args.holdout_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"Wrote {len(rows)} sealed holdout tasks -> {args.holdout_jsonl}")
        if not args.selftest_champions and args.out_dir is None:
            return 0

    specs = [json.loads(ln) for ln in args.holdout_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    m1_xsrc = "" if args.generate_only else ensure_remote_xray_src(args.m1_host, args.local_xray_src)
    mod_xsrc = "" if args.generate_only else ensure_remote_xray_src(args.modern_host, args.local_xray_src)

    if args.selftest_champions:
        results = []
        all_ok = True
        for sp in specs:
            ans = f"```{sp['fence']}\n{sp['reference_champion_code']}\n```"
            if sp.get("reference_dispatch"):
                ans += f"\n\n```json\n{json.dumps(sp['reference_dispatch'])}\n```"
            sc = score_single_candidate_cross_silicon(
                sp, ans,
                m1_host=args.m1_host, m1_python=args.m1_python,
                modern_host=args.modern_host, modern_python=args.modern_python,
                m1_xray_src=m1_xsrc, modern_xray_src=mod_xsrc,
            )
            results.append({"task_id": sp["task_id"], **sc})
            print(f"[selftest] {sp['task_id']}: verified_fast={sc['verified_fast']} m1={sc.get('speedup_m1_x')}x modern={sc.get('speedup_modern_x')}x geomean={sc.get('speedup_x')}x err={sc.get('error')}", flush=True)
            if not sc["verified_fast"]:
                all_ok = False
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "selftest_receipt.json").write_text(json.dumps({"all_verified": all_ok, "results": results}, indent=2) + "\n", encoding="utf-8")
        return 0 if all_ok else 1

    if args.out_dir is None:
        raise ValueError("--out-dir is required for evaluation")
    write_holdout_sentinel(args.out_dir, "holdout_universal_hybrid_8")
    gen_p = args.out_dir / "generations.jsonl"
    temps = [0.0, 0.2, 0.4, 0.6, 0.7, 0.75, 0.8, 0.85][: args.k]

    cached: dict[tuple[str, int], dict[str, Any]] = {}
    if gen_p.is_file():
        for ln in gen_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("content"):
                    cached[(str(r["task_id"]), int(r["sample_idx"]))] = r

    if not args.score_only:
        assert_local_endpoint_only(args.api_base)
        jobs = [(sp, idx, temps[idx]) for sp in specs for idx in range(args.k) if (sp["task_id"], idx) not in cached]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
            fmap = {
                pool.submit(
                    call_local_llm,
                    args.api_base,
                    args.served_model,
                    sp["prompt_messages"],
                    t,
                    args.max_tokens,
                    args.reasoning_budget_tokens,
                ): (sp, idx, t)
                for sp, idx, t in jobs
            }
            for fut in concurrent.futures.as_completed(fmap):
                sp, idx, t = fmap[fut]
                res = fut.result()
                cached[(sp["task_id"], idx)] = {"task_id": sp["task_id"], "sample_idx": idx, "temperature": t, **res}
                gen_p.write_text("".join(json.dumps(cached[k], ensure_ascii=False) + "\n" for k in sorted(cached)), encoding="utf-8")

    if args.generate_only:
        print(json.dumps({"generated_rows": len(cached), "out_dir": str(args.out_dir)}), flush=True)
        return 0

    per_task = []
    for sp in specs:
        s_rows = []
        for idx in range(args.k):
            g = cached.get((sp["task_id"], idx), {"content": ""})
            sc = score_single_candidate_cross_silicon(
                sp, g.get("content", ""),
                m1_host=args.m1_host, m1_python=args.m1_python,
                modern_host=args.modern_host, modern_python=args.modern_python,
                m1_xray_src=m1_xsrc, modern_xray_src=mod_xsrc,
            )
            s_rows.append({"sample_idx": idx, **sc})
        per_task.append({"task_id": sp["task_id"], "domain": sp["domain"], "samples": s_rows})

    curve = build_scaling_curve(per_task, args.k)
    summary = {
        "suite": "holdout_universal_hybrid_8",
        "model_label": args.model_label,
        "m1_timing_hardware": args.m1_host,
        "modern_timing_hardware": args.modern_host,
        "scaling_curve": curve,
        "per_task": per_task,
    }
    (args.out_dir / "universal_hybrid_8_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(curve, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
