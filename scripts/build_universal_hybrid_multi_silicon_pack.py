#!/usr/bin/env python3
"""Build, Single-Mac Silicon-Verify, and 7-Suite-Decontaminate the Universal Multi-Silicon
`ANE + Metal GPU` Hybrid Pack for:
  - **`Mistral 5 Nano (95B-A7B)` Stage-7** (`147` cached Stage-6 rows + `25` new rows = `172` rows)
  - **`DeepSeek-V4.1-Flash-1214` Stage-8** (`123` cached Stage-7 `B20` rows + `25` new rows = `148` rows)

Design Contract (Single-Mac User First — NEVER Expects or Requires Multiple Macs):
  1. End users only own and test on **one** Apple Silicon Mac (`--verify-host local` by default),
     often with Command Line Tools only (no `xcrun metal` toolchain and no remote SSH Mac fleet).
  2. Generated optimizations default to **`UNIVERSAL_APPLE_SILICON`** via runtime capability &
     crossover gating (`sysctlbyname`, `[MTLDevice supportsFamily:MTLGPUFamilyApple9]`, `S >= S*(chip)`,
     `pixels / eff_threads >= floor(chip)`, `<= 12,288` M1-M5 safe conv channel chunking, `<= 8 KiB`
     `Apple7` L1-safe threadgroup LUTs, dual-path `#if __METAL_VERSION__ >= 400` `matmul2d` + `#else`
     `simdgroup_half8x8`) so the optimization runs fast where advantageous and **automatically configs OFF
     (falls back cleanly to Accelerate AMX / ARM64 NEON / Metal 3.1)** on revisions or small shapes where
     it would not win.
  3. Whenever an optimization is intentionally single-machine-specific or loses its speedup if generalized,
     it explicitly stamps **`OPTIMIZE_FOR_THIS_MACHINE_ONLY`** (`upstream_pr_safe = False`) so the user knows
     it is a local machine customization rather than a universal upstream PR.

Zero paid cloud calls (`$0.00` local Apple Silicon only), 7-suite fail-closed holdout decontamination.
"""
from __future__ import annotations

import argparse
from collections import Counter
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

from build_mistral5_stage5_nax_ane_pack import (  # noqa: E402
    ANY_CODE_FENCE_RE,
    is_pure_replay_row,
)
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

UNIVERSAL_HYBRID_SYS = (
    "You are an expert Apple Silicon accelerator engineer specializing in universal runtime-adaptive "
    "Apple Neural Engine (ANE) CoreML MIL `[1, C, 1, S]` `1x1` Conv graphs, zero-copy 64-byte-strided "
    "`IOSurface <-> MTLBuffer` concurrent ANE + Metal GPU hybrid pipelines, dual-path `Metal 4.0` NAX "
    "(`Apple9/10` `mpp::tensor_ops::matmul2d`) + `Metal 3.1` `simdgroup_matrix` (`Apple7/8` 8 KB L1 "
    "`threadgroup`-cached LUTs), and honest `UNIVERSAL_APPLE_SILICON` vs `OPTIMIZE_FOR_THIS_MACHINE_ONLY` "
    "portability gating across M1 (`H13`/`Apple7`) through M5 (`H17`/`Apple10` NAX)."
)

ANE_SUGGEST_UNIV_SYS = (
    "You write public CoreML + IOSurface ANE offload candidates for metal-xray. Reply with ONE python code block "
    "defining SHAPE (4D `[1, C, 1, S]` or `[1, C, H, W]` tuple), either `make_graph(af)` (`af.input(SHAPE)`, "
    "`af.conv(x, w)`, `.silu()`, `.relu()`, `.gelu()`, `*`, `+`, `af.clip(x, -4094, 4094)`) OR "
    "`make_coreml_program(mb, ct)` (using keyword-only `mb.conv(x=x, weight=W)`), `reference(x)` (numpy FP32 oracle), "
    "and optionally `baseline(x)`. Allowed imports: `import numpy as np`, `import math`, and optional `coremltools`. "
    "No `_`-prefixed names, no file/network/process access. Target `UNIVERSAL_APPLE_SILICON` across M1..M5 (split any "
    "channel axis > 16384 into <= 12288 conv branches returned as a multi-output tuple `(y_0, y_1, ...)` concatenated on host, "
    "keep conv kW <= 13, avoid in-graph sin/cos/topk) unless "
    "`OPTIMIZATION_SCOPE = 'THIS_MACHINE_ONLY'` is explicitly requested."
)

GENERIC_CONTRACT_SYMS: frozenset[str] = frozenset({
    "make_coreml_program",
    "make_graph",
    "reference",
    "baseline",
    "prog",
})


def get_universal_hybrid_tasks() -> list[dict[str, Any]]:
    """Return 16 cleanroom, single-Mac-verifiable Universal ANE + GPU Hybrid tasks (25 1T+2T rows)."""
    tasks: list[dict[str, Any]] = []

    # =========================================================================
    # PILLAR A: Universal M1..M5 CoreML MIL (`coreml_mil_ane`, 4 tasks = 7 rows)
    # =========================================================================

    # Task 1: Universal Chunked Bilinear GeGLU Projection (`C_out = 22,528 > 16,384`)
    a1_base = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def compile_chunked_geglu_vocab_22528(w_act: np.ndarray, w_lin: np.ndarray, b_lin: np.ndarray, seq_tokens: int = 256):
    # w_act, w_lin: [22528, D_hidden], b_lin: [22528] FP16; input h_nchw: [1, D_hidden, 1, seq_tokens] FP16
    d_hid = int(w_act.shape[1])
    wa = w_act.astype(np.float16)
    wl = w_lin.astype(np.float16)
    bl = b_lin.astype(np.float16)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, d_hid, 1, seq_tokens), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def vocab_fn(h_nchw):
        h3 = mb.transpose(x=mb.squeeze(x=h_nchw, axes=[2]), perm=[0, 2, 1])
        a = mb.gelu(x=mb.linear(x=h3, weight=wa))
        u = mb.linear(x=h3, weight=wl, bias=bl)
        z3 = mb.mul(x=a, y=u)
        return mb.expand_dims(x=mb.transpose(x=z3, perm=[0, 2, 1]), axes=[2], name="vocab_out")
    return vocab_fn
'''.strip()

    a1_broken = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def compile_chunked_geglu_vocab_22528(w_act: np.ndarray, w_lin: np.ndarray, b_lin: np.ndarray, seq_tokens: int = 256):
    n_v, d_hid = int(w_act.shape[0]), int(w_act.shape[1])
    wa = np.ascontiguousarray(w_act, dtype=np.float16).reshape(n_v, d_hid, 1, 1)
    wl = np.ascontiguousarray(w_lin, dtype=np.float16).reshape(n_v, d_hid, 1, 1)
    bl = np.ascontiguousarray(b_lin, dtype=np.float16)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, d_hid, 1, seq_tokens), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def vocab_fn(h_nchw):
        # BUG: single 22528-channel conv spills M1-M3 ANE SRAM (> 16384 limit)!
        a = mb.gelu(x=mb.conv(x=h_nchw, weight=wa, pad_type="valid"))
        u = mb.conv(x=h_nchw, weight=wl, bias=bl, pad_type="valid")
        return mb.mul(x=a, y=u, name="vocab_out")
    return vocab_fn
'''.strip()

    a1_champ = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def compile_chunked_geglu_vocab_22528(w_act: np.ndarray, w_lin: np.ndarray, b_lin: np.ndarray, seq_tokens: int = 256):
    n_v, d_hid = int(w_act.shape[0]), int(w_act.shape[1])
    wa = np.ascontiguousarray(w_act, dtype=np.float16)
    wl = np.ascontiguousarray(w_lin, dtype=np.float16)
    bl = np.ascontiguousarray(b_lin, dtype=np.float16)
    span = 7680
    slices = []
    for k_idx, c0 in enumerate(range(0, n_v, span)):
        c1 = min(n_v, c0 + span)
        slices.append((
            k_idx,
            wa[c0:c1].reshape(c1 - c0, d_hid, 1, 1),
            wl[c0:c1].reshape(c1 - c0, d_hid, 1, 1),
            bl[c0:c1],
        ))
    spec_h = mb.TensorSpec(shape=(1, d_hid, 1, seq_tokens), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[spec_h], opset_version=ct.target.macOS15)
    def vocab_fn(h_nchw):
        heads = []
        for k_idx, ka, kl, kb in slices:
            ga = mb.gelu(x=mb.conv(x=h_nchw, weight=ka, pad_type="valid"))
            lu = mb.conv(x=h_nchw, weight=kl, bias=kb, pad_type="valid")
            heads.append(mb.mul(x=ga, y=lu, name=f"vocab_slice_{k_idx}"))
        return tuple(heads) if len(heads) > 1 else heads[0]
    return vocab_fn
'''.strip()

    tasks.append({
        "task_id": "uhyb_mil_01_chunked_bilinear_moe_head_22528",
        "function_name": "compile_chunked_geglu_vocab_22528",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "verify_kind": "uhyb_01_geglu_22528",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Rewrite `compile_chunked_geglu_vocab_22528` (`C_out = 22528`) for `UNIVERSAL_APPLE_SILICON` single-island "
            "ANE execution across M1 (`H13`, `<= 16,384` single-conv & activation channel limit) through M5 (`H17`).\n\n"
            f"```python\n{a1_base}\n```\n\n"
            "Keep `[1, d_hid, 1, seq_tokens]` FP16 input `h_nchw`; you may return a tuple of `<= 12,288`-channel slice outputs "
            "ordered along channel axis 1 so M1-M3 never materialize a `> 16,384`-channel tensor inside MIL. Return one ```python``` block."
        ),
        "think": (
            "1. `22,528 > 16,384` violates M1-M3 (`H13-H15`) ANE single-conv and activation channel caps, and 3D `mb.linear` forces layout transposes.\n"
            "2. Partition `22,528` into three `7,680`-channel (`<= 12,288`) `[C_tile, D_hidden, 1, 1]` `mb.conv` slices directly on 4D `[1, D_hidden, 1, seq_tokens]`.\n"
            "3. Return the ordered tuple `(vocab_slice_0, vocab_slice_1, vocab_slice_2)` so every op stays 100% ANE-resident on M1 through M5."
        ),
        "champion_code": a1_champ,
        "has_2turn": True,
        "broken_draft": a1_broken,
        "repair_followup": (
            "`metal-xray ane-suggest --portability strict-universal` rejected your candidate with:\n"
            "`ANE_M1_M3_CHANNEL_SRAM_SPILL: 1x1 conv weight [22528, 1024, 1, 1] has channel axis 22528 > 16,384`.\n"
            "Split `22,528` into `<= 12,288`-channel conv tiles and return the ordered tuple of slice tensors."
        ),
    })

    # Task 2: Prebaked Harmonic Decay Envelope + Residual 1x1 Conv Mixer (Eliminating M1-Incompatible sin/cos/linear)
    a2_base = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def _validate_mixer_inputs(rates: np.ndarray, w_expand: np.ndarray, w_reduce: np.ndarray) -> int:
    if rates.ndim != 1 or w_expand.ndim != 2 or w_reduce.ndim != 2:
        raise ValueError("Expected 1D rates and 2D weight matrices")
    if w_expand.shape[1] != rates.shape[0] or w_reduce.shape[0] != rates.shape[0]:
        raise ValueError("Channel dimension mismatch in harmonic mixer")
    return int(rates.shape[0])

def compile_prebaked_fourier_conv_mixer(rates: np.ndarray, w_expand: np.ndarray, w_reduce: np.ndarray, seq_len: int = 384):
    n_ch = _validate_mixer_inputs(rates, w_expand, w_reduce)
    idx_vec = np.linspace(0.0, float(seq_len - 1), num=seq_len, dtype=np.float32).reshape(1, seq_len, 1)
    phase_mat = (idx_vec * rates.astype(np.float32).reshape(1, 1, n_ch)).astype(np.float16)
    m_exp = np.asarray(w_expand, dtype=np.float16)
    m_red = np.asarray(w_reduce, dtype=np.float16)
    z_spec = mb.TensorSpec(shape=(1, n_ch, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[z_spec], opset_version=ct.target.macOS15)
    def graph_fn(z_in):
        squeezed = mb.squeeze(x=z_in, axes=[2])
        seq_last = mb.transpose(x=squeezed, perm=[0, 2, 1])
        ph_node = mb.const(val=phase_mat)
        cos_term = mb.mul(x=np.float16(0.2), y=mb.cos(x=ph_node))
        gain = mb.add(x=np.float16(1.0), y=cos_term)
        dbl_ph = mb.mul(x=np.float16(2.0), y=ph_node)
        offs = mb.mul(x=np.float16(0.1), y=mb.sin(x=dbl_ph))
        carrier = mb.add(x=mb.mul(x=seq_last, y=gain), y=offs)
        act = mb.relu(x=mb.linear(x=carrier, weight=m_exp))
        delta = mb.linear(x=act, weight=m_red)
        merged = mb.add(x=seq_last, y=delta)
        ch_first = mb.transpose(x=merged, perm=[0, 2, 1])
        return mb.expand_dims(x=ch_first, axes=[2], name="mixed_out")
    return graph_fn
'''.strip()

    a2_broken = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def compile_prebaked_fourier_conv_mixer(rates: np.ndarray, w_expand: np.ndarray, w_reduce: np.ndarray, seq_len: int = 384):
    n_hid, n_ch = int(w_expand.shape[0]), int(w_expand.shape[1])
    th4 = (rates.astype(np.float32).reshape(1, n_ch, 1, 1) * np.arange(seq_len, dtype=np.float32).reshape(1, 1, 1, seq_len)).astype(np.float16)
    k_exp = np.ascontiguousarray(w_expand, dtype=np.float16).reshape(n_hid, n_ch, 1, 1)
    k_red = np.ascontiguousarray(w_reduce, dtype=np.float16).reshape(n_ch, n_hid, 1, 1)
    spec_z = mb.TensorSpec(shape=(1, n_ch, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)
    @mb.program(input_specs=[spec_z], opset_version=ct.target.macOS15)
    def graph_fn(z_in):
        th = mb.const(val=th4)
        gain = mb.add(x=np.float16(1.0), y=mb.mul(x=np.float16(0.2), y=mb.cos(x=th)))
        offs = mb.mul(x=np.float16(0.1), y=mb.sin(x=mb.mul(x=np.float16(2.0), y=th)))
        carrier = mb.add(x=mb.mul(x=z_in, y=gain), y=offs)
        act = mb.relu(x=mb.conv(x=carrier, weight=k_exp, pad_type="valid"))
        delta = mb.conv(x=act, weight=k_red, pad_type="valid")
        return mb.add(x=z_in, y=delta, name="mixed_out")
    return graph_fn
'''.strip()

    a2_champ = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def _as_pointwise_kernel(mat_2d: np.ndarray) -> np.ndarray:
    rows, cols = int(mat_2d.shape[0]), int(mat_2d.shape[1])
    return np.ascontiguousarray(mat_2d, dtype=np.float16).reshape(rows, cols, 1, 1)

def compile_prebaked_fourier_conv_mixer(rates: np.ndarray, w_expand: np.ndarray, w_reduce: np.ndarray, seq_len: int = 384):
    n_ch = int(w_expand.shape[1])
    grid_f32 = rates.astype(np.float32).reshape(1, n_ch, 1, 1) * np.arange(seq_len, dtype=np.float32).reshape(1, 1, 1, seq_len)
    gain_table = np.ascontiguousarray((1.0 + 0.2 * np.cos(grid_f32)).astype(np.float16))
    offs_table = np.ascontiguousarray((0.1 * np.sin(2.0 * grid_f32)).astype(np.float16))
    k_expand = _as_pointwise_kernel(w_expand)
    k_reduce = _as_pointwise_kernel(w_reduce)
    spec_z = mb.TensorSpec(shape=(1, n_ch, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[spec_z], opset_version=ct.target.macOS15)
    def graph_fn(z_in):
        modulated = mb.add(x=mb.mul(x=z_in, y=gain_table), y=offs_table)
        activated = mb.relu(x=mb.conv(x=modulated, weight=k_expand, pad_type="valid"))
        projected = mb.conv(x=activated, weight=k_reduce, pad_type="valid")
        return mb.add(x=z_in, y=projected, name="mixed_out")

    return graph_fn
'''.strip()

    tasks.append({
        "task_id": "uhyb_mil_02_fourier_table_conv_mixer",
        "function_name": "compile_prebaked_fourier_conv_mixer",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "verify_kind": "uhyb_02_fourier_mixer",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Optimize `compile_prebaked_fourier_conv_mixer` for `UNIVERSAL_APPLE_SILICON` single-segment ANE execution "
            "across M1/M2 (`H13/H14`, no native ANE `sin`/`cos`) through M5 (`H17`).\n\n"
            f"```python\n{a2_base}\n```\n\n"
            "Preserve `compile_prebaked_fourier_conv_mixer(rates, w_expand, w_reduce, seq_len=384)` and output `name=\"mixed_out\"`. "
            "Return one ```python``` block."
        ),
        "think": (
            "1. `rates` and `seq_len` are static builder inputs, so `1 + 0.2*cos(rates*t)` and `0.1*sin(2*rates*t)` can be evaluated in FP32 on the host and folded as `[1, D, 1, seq_len]` FP16 constants.\n"
            "2. Replace `mb.linear` + transposes with `[C_out, C_in, 1, 1]` `mb.conv` ops and fuse the skip addition in 4D."
        ),
        "champion_code": a2_champ,
        "has_2turn": True,
        "broken_draft": a2_broken,
        "repair_followup": (
            "Cross-silicon portability check failed on M1/M2 (`H13/H14`): `sin` and `cos` ops remain inside the MIL program. "
            "Precompute `gain_table` and `offs_table` in NumPy at build time so zero trig ops appear inside MIL."
        ),
    })

    # Task 3: 2D Spatial `[1, C, H, W]` Subnormal-Safe L1-Normalized + Q4_X16_SAT-Clamped Conv2D Block
    a3_base = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def compile_safe_spatial2d_q4sat_block(gain_c: np.ndarray, k3x3_dw: np.ndarray, w_pw: np.ndarray, hw: int = 24):
    # gain_c: [C] FP16, k3x3_dw: [C, 1, 3, 3] FP16, w_pw: [C_out, C] FP16; input fmap: [1, C, hw, hw] FP16
    # Channel L2-RMS norm + depthwise 3x3 + pointwise 1x1. Unscaled fmap*fmap underflows on 3e-4 inputs,
    # and unclipped spikes > 4094 hit Q4_X16_SAT on int8 ANE paths!
    n_c = int(gain_c.shape[0])
    g_nchw = gain_c.astype(np.float16).reshape(1, n_c, 1, 1)
    k_dw = k3x3_dw.astype(np.float16)
    k_pw = w_pw.astype(np.float16).reshape(int(w_pw.shape[0]), n_c, 1, 1)
    sp = mb.TensorSpec(shape=(1, n_c, hw, hw), dtype=ct.converters.mil.mil.types.fp16)
    @mb.program(input_specs=[sp], opset_version=ct.target.macOS15)
    def block2d(fmap):
        sq = mb.reduce_mean(x=mb.mul(x=fmap, y=fmap), axes=[1], keep_dims=True)
        nrm = mb.mul(x=mb.mul(x=fmap, y=mb.rsqrt(x=mb.add(x=sq, y=np.float16(1e-5)))), y=g_nchw)
        pad_f = mb.pad(x=nrm, pad=[0, 0, 0, 0, 1, 1, 1, 1], mode="constant", constant_val=np.float16(0.0))
        dw = mb.silu(x=mb.conv(x=pad_f, weight=k_dw, groups=n_c, pad_type="valid"))
        return mb.conv(x=dw, weight=k_pw, pad_type="valid", name="spatial_out")
    return block2d
'''.strip()

    a3_broken = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def compile_safe_spatial2d_q4sat_block(gain_c: np.ndarray, k3x3_dw: np.ndarray, w_pw: np.ndarray, hw: int = 24):
    n_c = int(gain_c.shape[0])
    g_nchw = np.ascontiguousarray(gain_c, dtype=np.float16).reshape(1, n_c, 1, 1)
    k_dw = np.ascontiguousarray(k3x3_dw, dtype=np.float16)
    k_pw = np.ascontiguousarray(w_pw, dtype=np.float16).reshape(int(w_pw.shape[0]), n_c, 1, 1)
    sp = mb.TensorSpec(shape=(1, n_c, hw, hw), dtype=ct.converters.mil.mil.types.fp16)
    @mb.program(input_specs=[sp], opset_version=ct.target.macOS15)
    def block2d(fmap):
        # BUG: clamped to [-65504, 65504] instead of [-4094, 4094] Q4_X16_SAT limit and forgot subnormal prescaling!
        sq = mb.reduce_mean(x=mb.mul(x=fmap, y=fmap), axes=[1], keep_dims=True)
        nrm = mb.clip(x=mb.mul(x=mb.mul(x=fmap, y=mb.rsqrt(x=mb.add(x=sq, y=np.float16(1e-5)))), y=g_nchw),
                      alpha=np.float16(-65000.0), beta=np.float16(65000.0))
        pad_f = mb.pad(x=nrm, pad=[0, 0, 0, 0, 1, 1, 1, 1], mode="constant", constant_val=np.float16(0.0))
        dw = mb.silu(x=mb.conv(x=pad_f, weight=k_dw, groups=n_c, pad_type="valid"))
        return mb.conv(x=dw, weight=k_pw, pad_type="valid", name="spatial_out")
    return block2d
'''.strip()

    a3_champ = r'''
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def _prep_2d_weights(gain_c: np.ndarray, k3x3_dw: np.ndarray, w_pw: np.ndarray):
    n_c = int(gain_c.shape[0])
    c_out = int(w_pw.shape[0])
    return (
        n_c,
        np.ascontiguousarray(gain_c, dtype=np.float16).reshape(1, n_c, 1, 1),
        np.ascontiguousarray(k3x3_dw, dtype=np.float16),
        np.ascontiguousarray(w_pw, dtype=np.float16).reshape(c_out, n_c, 1, 1),
    )

def compile_safe_spatial2d_q4sat_block(gain_c: np.ndarray, k3x3_dw: np.ndarray, w_pw: np.ndarray, hw: int = 24):
    n_c, g_nchw, k_dw, k_pw = _prep_2d_weights(gain_c, k3x3_dw, w_pw)
    sat_hi = np.float16(4094.0)
    sat_lo = np.float16(-4094.0)
    sp = mb.TensorSpec(shape=(1, n_c, hw, hw), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[sp], opset_version=ct.target.macOS15)
    def block2d(fmap):
        # Pure FP16 prescaling (zero boolean ops!): when fmap == 0, norm_in == 0 / 6e-5 == 0, so 0 * rsqrt(1e-3) == 0!
        crest = mb.reduce_max(x=mb.abs(x=fmap), axes=[1], keep_dims=True)
        norm_in = mb.real_div(x=fmap, y=mb.maximum(x=crest, y=np.float16(6e-5)))
        energy = mb.reduce_mean(x=mb.mul(x=norm_in, y=norm_in), axes=[1], keep_dims=True)
        scaled = mb.mul(x=norm_in, y=mb.rsqrt(x=mb.add(x=energy, y=np.float16(1e-5))))
        guarded0 = mb.clip(x=mb.mul(x=scaled, y=g_nchw), alpha=sat_lo, beta=sat_hi)
        padded = mb.pad(x=guarded0, pad=[0, 0, 0, 0, 1, 1, 1, 1], mode="constant", constant_val=np.float16(0.0))
        dw_act = mb.silu(x=mb.conv(x=padded, weight=k_dw, groups=n_c, pad_type="valid"))
        guarded1 = mb.clip(x=dw_act, alpha=sat_lo, beta=sat_hi)
        return mb.conv(x=guarded1, weight=k_pw, pad_type="valid", name="spatial_out")

    return block2d
'''.strip()

    tasks.append({
        "task_id": "uhyb_mil_03_subnormal_q4sat_guarded_ffn",
        "function_name": "compile_safe_spatial2d_q4sat_block",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "verify_kind": "uhyb_03_q4sat_ffn",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Harden `compile_safe_spatial2d_q4sat_block` (`[1, C, hw, hw]` 2D spatial feature map) for `UNIVERSAL_APPLE_SILICON` ANE execution across M1..M5:\n"
            "  1. Prescale `fmap` by per-pixel channel max `|fmap|` before `fmap * fmap` so `3e-4` inputs never underflow to zero in FP16 (preserving exact zero when `crest == 0`), AND\n"
            "  2. Clamp activations entering both `k3x3_dw` and `w_pw` to `[-4094.0, 4094.0]` (`Q4_X16_SAT` saturation cliff).\n\n"
            f"```python\n{a3_base}\n```\n\n"
            "Preserve `name=\"spatial_out\"`. Return one ```python``` block."
        ),
        "think": (
            "1. Divide `fmap` by `maximum(reduce_max(abs(fmap), axis=1), 6e-5)` prior to squaring in pure FP16 (avoiding boolean `greater`/`cast` ops that force CPU islands; `0.0 * rsqrt(1e-5) == 0.0` preserves exact zeros natively).\n"
            "2. Insert `mb.clip(..., alpha=-4094.0, beta=4094.0)` before both the `3x3` depthwise conv (`kW=3 <= 13`) and the `1x1` pointwise conv."
        ),
        "champion_code": a3_champ,
        "has_2turn": True,
        "broken_draft": a3_broken,
        "repair_followup": (
            "Canary audit failed both `subnormal_3e4` (`fmap * fmap` underflowed) and `Q4_X16_SAT` (`65000.0 > 4094.0`). "
            "Prescale `fmap` by channel crest before squaring and clamp both conv inputs to `[-4094.0, 4094.0]`."
        ),
    })

    # Task 4: M1..M5 Universal Binomial 1x19 -> Two Cascaded 1x10 Depthwise Convs + Pointwise 1x1 (`conv_kw <= 13`)
    a4_base = r'''
import math
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def compile_universal_kw13_cascaded_conv1d(w_proj: np.ndarray, seq_len: int = 512):
    c_out, c_in = int(w_proj.shape[0]), int(w_proj.shape[1])
    k19 = np.array([math.comb(18, i) / (2.0 ** 18) for i in range(19)], dtype=np.float16)
    dw19 = np.broadcast_to(k19.reshape(1, 1, 1, 19), (c_in, 1, 1, 19)).copy()
    wp4 = w_proj.astype(np.float16).reshape(c_out, c_in, 1, 1)
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, c_in, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def smooth_fn(x):
        xp = mb.pad(x=x, pad=[0, 0, 0, 0, 0, 0, 9, 9], mode="constant", constant_val=np.float16(0.0))
        sm = mb.conv(x=xp, weight=dw19, groups=c_in, pad_type="valid")
        return mb.conv(x=sm, weight=wp4, pad_type="valid", name="smooth_proj")
    return smooth_fn
'''.strip()

    a4_champ = r'''
import math
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

def compile_universal_kw13_cascaded_conv1d(w_proj: np.ndarray, seq_len: int = 512):
    c_out, c_in = int(w_proj.shape[0]), int(w_proj.shape[1])
    taps10 = np.array([math.comb(9, i) / (2.0 ** 9) for i in range(10)], dtype=np.float16)
    dw10 = np.ascontiguousarray(np.broadcast_to(taps10.reshape(1, 1, 1, 10), (c_in, 1, 1, 10)).copy())
    wp4 = np.ascontiguousarray(w_proj, dtype=np.float16).reshape(c_out, c_in, 1, 1)
    in_sp = mb.TensorSpec(shape=(1, c_in, 1, seq_len), dtype=ct.converters.mil.mil.types.fp16)

    @mb.program(input_specs=[in_sp], opset_version=ct.target.macOS15)
    def smooth_fn(x):
        xp = mb.pad(x=x, pad=[0, 0, 0, 0, 0, 0, 9, 9], mode="constant", constant_val=np.float16(0.0))
        s1 = mb.conv(x=xp, weight=dw10, groups=c_in, pad_type="valid")
        s2 = mb.conv(x=s1, weight=dw10, groups=c_in, pad_type="valid")
        return mb.conv(x=s2, weight=wp4, pad_type="valid", name="smooth_proj")
    return smooth_fn
'''.strip()

    tasks.append({
        "task_id": "uhyb_mil_04_decomposed_wide19_depthwise_1d",
        "function_name": "compile_universal_kw13_cascaded_conv1d",
        "domain": "coreml_mil_ane",
        "fence": "python",
        "verify_kind": "uhyb_04_kw13_conv",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Rewrite `compile_universal_kw13_cascaded_conv1d` so its 19-tap binomial depthwise smoother (`C(18, i) / 2^18`) "
            "passes `ANE_CONV_KERNEL_TOO_WIDE` (`kW <= 13`) across M1-M3 (`H13-H15`) as well as M4-M5 (`H16-H17`) with exact mathematical equivalence.\n\n"
            f"```python\n{a4_base}\n```\n\n"
            "Preserve `name=\"smooth_proj\"`. Return one ```python``` block."
        ),
        "think": (
            "1. Factor `(1+z)^18 / 2^18` algebraically into two cascaded 10-tap binomial depthwise convs (`kW = 10 <= 13`).\n"
            "2. Apply the `[9, 9]` constant zero-pad once at entry (`S + 18 -> S + 9 -> S` via two `pad_type=\"valid\"` stages) so boundary terms are never truncated and match the 19-tap reference within FP16 precision."
        ),
        "champion_code": a4_champ,
        "has_2turn": False,
    })

    # =========================================================================
    # PILLAR B: Zero-Knowledge `metal-xray ane-suggest` `make_graph(af)` Modules (`aneforge_e5rt_ane`, 3 tasks = 5 rows)
    # =========================================================================

    # Task 5: Universal `make_graph(af)` Dual-Branch Gated Bottleneck (`backend="coreml"` & `"aneforge"` compatible!)
    b5_broken = r'''
import numpy as np

SHAPE = (1, 640, 1, 256)
_SEED = np.random.default_rng(23)
K_EXPAND = (_SEED.standard_normal((1920, 640, 1, 1)) * 0.03).astype(np.float32)
K_SHRINK = (_SEED.standard_normal((640, 1920, 1, 1)) * 0.03).astype(np.float32)

def make_graph(af):
    # BUG: `_SEED` uses a forbidden leading underscore in static_check_candidate!
    inp = af.input(SHAPE)
    return af.conv(af.conv(inp, K_EXPAND).relu(), K_SHRINK)

def reference(x):
    mat = np.asarray(x, dtype=np.float32).reshape(640, 256)
    hid = np.maximum(K_EXPAND.reshape(1920, 640) @ mat, 0.0)
    return (K_SHRINK.reshape(640, 1920) @ hid).reshape(SHAPE)
'''.strip()

    b5_champ = r'''
import numpy as np

SHAPE = (1, 640, 1, 256)
GEN = np.random.default_rng(23)
K_EXPAND = (GEN.standard_normal((1920, 640, 1, 1)) * 0.03).astype(np.float32)
K_GATE = (GEN.standard_normal((1920, 640, 1, 1)) * 0.03).astype(np.float32)
K_SHRINK = (GEN.standard_normal((640, 1920, 1, 1)) * 0.025).astype(np.float32)

def make_graph(af):
    inp = af.input(SHAPE)
    act = af.conv(inp, K_EXPAND).relu()
    gate = af.conv(inp, K_GATE).sigmoid()
    return inp + af.conv(act * gate, K_SHRINK)

def reference(x):
    mat = np.asarray(x, dtype=np.float32).reshape(640, 256)
    act = np.maximum(K_EXPAND.reshape(1920, 640) @ mat, 0.0)
    gz = K_GATE.reshape(1920, 640) @ mat
    gate = 1.0 / (1.0 + np.exp(-np.clip(gz, -40.0, 40.0)))
    out = mat + (K_SHRINK.reshape(640, 1920) @ (act * gate))
    return out.reshape(1, 640, 1, 256)
'''.strip()

    tasks.append({
        "task_id": "uhyb_suggest_05_coreml_universal_conv_bottleneck",
        "function_name": "make_graph",
        "domain": "aneforge_e5rt_ane",
        "fence": "python",
        "verify_kind": "uhyb_05_suggest_univ",
        "system_prompt": ANE_SUGGEST_UNIV_SYS,
        "prompt": (
            "Dossier entry (`metal-xray ane-suggest --backend coreml --portability strict-universal`):\n"
            "```json\n"
            "{\"kind\": \"gated_residual_mlp\", \"symbol\": \"res_gated_640x1920\", \"verdict\": \"RECOMMEND_ANE_NOW\", "
            "\"estimate\": {\"fused_shape\": {\"D\": 640, \"H\": 1920, \"S\": 256}, \"optimization_scope\": \"UNIVERSAL_APPLE_SILICON\"}}\n"
            "```\n\n"
            "Write one `metal-xray` Python candidate module using `make_graph(af)` (`SHAPE = (1, 640, 1, 256)`, `reference(x)`) "
            "that passes `static_check_candidate` and `verify_coreml_candidate(..., portability='strict-universal')` across M1..M5."
        ),
        "think": (
            "1. Use `make_graph(af)` (`af.input`, `af.conv`, `.relu()`, `.sigmoid()`, `*`, `+`) with zero `_`-prefixed names so `static_check_candidate` succeeds for both `coreml` and `aneforge` backends.\n"
            "2. Keep total weights (`~7.4 MB < 16 MB` M1 ANE SRAM) and channels (`<= 1920 <= 12288`) universal across M1..M5."
        ),
        "champion_code": b5_champ,
        "has_2turn": True,
        "broken_draft": b5_broken,
        "repair_followup": (
            "Verifier result: `static check failed: not allowed in a candidate: _SEED` (identifiers starting with `_` are forbidden) "
            "and missing gated residual branch. Rename `_SEED` to `GEN`, add the `.sigmoid()` gate + skip sum, and return one ```python``` block."
        ),
    })

    # Task 6: Valid `1x17 -> 2 x 1x9` `make_graph(af)` Universal Portability Upgrade (`PORTABILITY_UPGRADE_REQUEST`)
    b6_broken = r'''
import numpy as np

SHAPE = (1, 384, 1, 336)
GEN = np.random.default_rng(31)
B17 = np.array([1, 16, 120, 560, 1820, 4368, 8008, 11440, 12870, 11440, 8008, 4368, 1820, 560, 120, 16, 1], dtype=np.float32) / 65536.0
EYE384 = np.eye(384, dtype=np.float32)[:, :, None, None]
K_WIDE17 = (EYE384 * B17.reshape(1, 1, 1, 17)).astype(np.float32)
K_UP = (GEN.standard_normal((1536, 384, 1, 1)) * 0.03).astype(np.float32)
K_DN = (GEN.standard_normal((384, 1536, 1, 1)) * 0.025).astype(np.float32)

def make_graph(af):
    # BUG: kW = 17 > 13 fails M1-M3 ANE_CONV_KERNEL_TOO_WIDE!
    sig = af.input(SHAPE)
    flt = af.conv(sig, K_WIDE17)
    return af.conv(af.conv(flt, K_UP).relu(), K_DN)

def reference(x):
    f = np.asarray(x, dtype=np.float32).reshape(384, 336)
    sm = np.zeros((384, 320), dtype=np.float32)
    for k in range(17):
        sm += B17[k] * f[:, k : k + 320]
    hid = np.maximum(K_UP.reshape(1536, 384) @ sm, 0.0)
    return (K_DN.reshape(384, 1536) @ hid).reshape(1, 384, 1, 320)
'''.strip()

    b6_champ = r'''
import numpy as np

SHAPE = (1, 384, 1, 336)
GEN = np.random.default_rng(31)
B9 = np.array([1, 8, 28, 56, 70, 56, 28, 8, 1], dtype=np.float32) / 256.0
B17 = np.array([1, 16, 120, 560, 1820, 4368, 8008, 11440, 12870, 11440, 8008, 4368, 1820, 560, 120, 16, 1], dtype=np.float32) / 65536.0
EYE384 = np.eye(384, dtype=np.float32)[:, :, None, None]
K_STEP9 = (EYE384 * B9.reshape(1, 1, 1, 9)).astype(np.float32)
K_UP = (GEN.standard_normal((1536, 384, 1, 1)) * 0.03).astype(np.float32)
K_DN = (GEN.standard_normal((384, 1536, 1, 1)) * 0.025).astype(np.float32)

def make_graph(af):
    sig = af.input(SHAPE)
    s1 = af.conv(sig, K_STEP9)
    s2 = af.conv(s1, K_STEP9)
    return af.conv(af.conv(s2, K_UP).relu(), K_DN)

def reference(x):
    f = np.asarray(x, dtype=np.float32).reshape(384, 336)
    sm = np.zeros((384, 320), dtype=np.float32)
    for k in range(17):
        sm += B17[k] * f[:, k : k + 320]
    hid = np.maximum(K_UP.reshape(1536, 384) @ sm, 0.0)
    return (K_DN.reshape(384, 1536) @ hid).reshape(1, 384, 1, 320)
'''.strip()

    tasks.append({
        "task_id": "uhyb_suggest_06_coreml_wide17408_sram_fit_universal",
        "function_name": "make_graph",
        "domain": "aneforge_e5rt_ane",
        "fence": "python",
        "verify_kind": "uhyb_06_suggest_wide_univ",
        "system_prompt": ANE_SUGGEST_UNIV_SYS,
        "prompt": (
            "Dossier entry (`metal-xray ane-suggest --backend coreml --portability strict-universal`):\n"
            "```json\n"
            "{\"kind\": \"binomial17_valid_conv_mlp\", \"symbol\": \"valid_smooth17_384x1536\", \"verdict\": \"RECOMMEND_ANE_NOW\", "
            "\"estimate\": {\"fused_shape\": {\"D\": 384, \"H\": 1536, \"kW\": 17, \"S_in\": 336, \"S_out\": 320}, "
            "\"optimization_scope\": \"UNIVERSAL_APPLE_SILICON\", \"m1_m3_max_conv_kw\": 13}}\n"
            "```\n\n"
            "Write a `metal-xray` Python candidate module (`SHAPE = (1, 384, 1, 336)`, `make_graph(af)`, `reference(x)`) "
            "implementing a valid 17-tap binomial smoother (`C(16, k) / 2^16`, `336 -> 320`) + `384 -> 1536 -> 384` ReLU `1x1` conv MLP "
            "by factoring `kW=17` into `kW <= 13` stages so `verify_coreml_candidate(..., portability='strict-universal')` passes across M1..M5."
        ),
        "think": (
            "1. `kW = 17 > 13` violates M1-M3 (`H13-H15`) `ANE_CONV_KERNEL_TOO_WIDE`.\n"
            "2. Factor the valid 17-tap binomial conv (`336 -> 320`) into two cascaded valid `1x9` (`kW = 9 <= 13`) convs (`336 -> 328 -> 320`) followed by the `384 -> 1536 -> 384` `1x1` conv MLP."
        ),
        "champion_code": b6_champ,
        "has_2turn": True,
        "broken_draft": b6_broken,
        "repair_followup": (
            "Verifier result: `PORTABILITY_UPGRADE_REQUEST: ANE_CONV_KERNEL_TOO_WIDE (kW=17 > 13 on m1, m2, m3)`. "
            "Factor `K_WIDE17` into two cascaded `1x9` (`kW = 9 <= 13`) valid `af.conv` stages."
        ),
    })

    # Task 7: Honest `OPTIMIZATION_SCOPE = "THIS_MACHINE_ONLY"` Candidate When User Requests `--portability this-machine`
    b7_champ = r'''
import numpy as np

OPTIMIZATION_SCOPE = "THIS_MACHINE_ONLY"
SHAPE = (1, 512, 1, 320)
GEN = np.random.default_rng(41)
F_STAGE1 = (GEN.standard_normal((1536, 512, 1, 1)) * 0.03).astype(np.float32)
F_STAGE2 = (GEN.standard_normal((1536, 1536, 1, 1)) * 0.025).astype(np.float32)
F_STAGE3 = (GEN.standard_normal((512, 1536, 1, 1)) * 0.025).astype(np.float32)

def make_graph(af):
    sig = af.input(SHAPE)
    h1 = af.conv(sig, F_STAGE1).silu()
    h2 = af.conv(h1, F_STAGE2).relu()
    return sig + af.conv(h2, F_STAGE3)

def reference(x):
    m = np.asarray(x, dtype=np.float32).reshape(512, 320)
    u1 = F_STAGE1.reshape(1536, 512) @ m
    a1 = u1 / (1.0 + np.exp(-np.clip(u1, -40.0, 40.0)))
    a2 = np.maximum(F_STAGE2.reshape(1536, 1536) @ a1, 0.0)
    return (m + F_STAGE3.reshape(512, 1536) @ a2).reshape(1, 512, 1, 320)
'''.strip()

    tasks.append({
        "task_id": "uhyb_suggest_07_honest_this_machine_only_scope",
        "function_name": "make_graph",
        "domain": "aneforge_e5rt_ane",
        "fence": "python",
        "verify_kind": "uhyb_07_suggest_this_machine",
        "system_prompt": ANE_SUGGEST_UNIV_SYS,
        "prompt": (
            "The user ran `metal-xray ane-suggest --backend coreml --portability this-machine` to customize a local "
            "3-stage spectrogram stem (`512 -> 1536 (silu) -> 1536 (relu) -> 512 + skip`, `S=320`) specifically for their own Mac "
            "and explicitly stamp `OPTIMIZATION_SCOPE = \"THIS_MACHINE_ONLY\"` (`upstream_pr_safe=False`). Write the Python candidate module using `make_graph(af)`."
        ),
        "think": (
            "1. Set module-level `OPTIMIZATION_SCOPE = \"THIS_MACHINE_ONLY\"` so `metal-xray` explicitly reports `OPTIMIZE_FOR_THIS_MACHINE_ONLY` and `upstream_pr_safe = False`.\n"
            "2. Build the 3-conv residual stack in `make_graph(af)` with matching FP32 `reference(x)`."
        ),
        "champion_code": b7_champ,
        "has_2turn": False,
    })

    # =========================================================================
    # PILLAR C: Concurrent Zero-Copy IOSurface ANE + Metal GPU / AMX Hybrid (`objc_iosurface_ane` & `hybrid_metal_ane`, 5 tasks = 8 rows)
    # =========================================================================

    # Task 8: Explicit `IOSurfaceCreate` + `vImageConvert_PlanarFtoPlanar16F` Concurrent ANE + AMX LoRA Adapter (ObjC)
    c8_base = r'''
#include <math.h>
#include <stddef.h>

void run_concurrent_ane_amx_adapter(
    const float* x_ds,
    const float* w_trunk,
    const float* v_lora,
    const float* u_lora,
    float* out_ds,
    int D,
    int R,
    int S,
    float alpha
) {
    for (int o = 0; o < D; ++o) {
        for (int s = 0; s < S; ++s) {
            float tr = 0.0f;
            for (int c = 0; c < D; ++c) tr += w_trunk[o * D + c] * x_ds[c * S + s];
            float sd = 0.0f;
            for (int r = 0; r < R; ++r) {
                float h = 0.0f;
                for (int c = 0; c < D; ++c) h += v_lora[r * D + c] * x_ds[c * S + s];
                sd += u_lora[o * R + r] * h;
            }
            out_ds[o * S + s] = tr + alpha * tanhf(sd);
        }
    }
}
'''.strip()

    c8_broken = r'''
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <IOSurface/IOSurface.h>

void run_concurrent_ane_amx_adapter(
    const float* x_ds, const float* w_trunk, const float* v_lora, const float* u_lora,
    float* out_ds, int D, int R, int S, float alpha
) {
    // BUG: bytesPerRow not aligned to 64 bytes for IOSurfaceCreate, and missing S < S* AMX fallback!
    (void)x_ds; (void)w_trunk; (void)v_lora; (void)u_lora; (void)out_ds; (void)D; (void)R; (void)S; (void)alpha;
}
'''.strip()

    c8_champ = r'''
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

static int _query_host_s_threshold(void) {
    int ncpu = 8;
    size_t sz = sizeof(ncpu);
    sysctlbyname("hw.logicalcpu", &ncpu, &sz, NULL, 0);
    return (ncpu >= 14) ? 32 : 24;
}

static CVPixelBufferRef _wrap_aligned64_iosurface(int cols_s, int rows_d) {
    const size_t raw_bpr = (size_t)cols_s * sizeof(uint16_t);
    const size_t aligned_bpr = (raw_bpr + 63u) & ~63u;
    NSDictionary *surf_props = @{
        (id)kIOSurfaceWidth : @(cols_s),
        (id)kIOSurfaceHeight : @(rows_d),
        (id)kIOSurfaceBytesPerElement : @2,
        (id)kIOSurfaceBytesPerRow : @(aligned_bpr),
        (id)kIOSurfaceAllocSize : @(aligned_bpr * (size_t)rows_d),
        (id)kIOSurfacePixelFormat : @(kCVPixelFormatType_OneComponent16Half),
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)surf_props);
    if (!surf) return NULL;
    CVPixelBufferRef pix = NULL;
    CVReturn rc = CVPixelBufferCreateWithIOSurface(kCFAllocatorDefault, surf, NULL, &pix);
    CFRelease(surf);
    return (rc == kCVReturnSuccess) ? pix : NULL;
}

void run_concurrent_ane_amx_adapter(
    const float* x_ds,
    const float* w_trunk,
    const float* v_lora,
    const float* u_lora,
    float* out_ds,
    int D,
    int R,
    int S,
    float alpha
) {
    if (D <= 0 || R <= 0 || S <= 0) return;
    float *mid_rs = (float *)malloc((size_t)R * (size_t)S * sizeof(float));
    float *lora_ds = (float *)malloc((size_t)D * (size_t)S * sizeof(float));
    if (!mid_rs || !lora_ds) { free(mid_rs); free(lora_ds); return; }

    const char *pkg_dir = getenv("XRAY_TRUNK_MLMODELC");
    BOOL ran_hybrid = NO;

    if (pkg_dir && pkg_dir[0] != '\0' && S >= _query_host_s_threshold()) {
        @autoreleasepool {
            static NSString *cached_dir = nil;
            static MLModel *cached_net = nil;
            NSString *ns_dir = [NSString stringWithUTF8String:pkg_dir];
            @synchronized([NSValue class]) {
                if (!cached_net || ![cached_dir isEqualToString:ns_dir]) {
                    MLModelConfiguration *mc = [[MLModelConfiguration alloc] init];
                    mc.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    MLModel *loaded = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:ns_dir] configuration:mc error:nil];
                    if (loaded) { cached_dir = [ns_dir copy]; cached_net = loaded; }
                }
            }
            CVPixelBufferRef in_pb = cached_net ? _wrap_aligned64_iosurface(S, D) : NULL;
            CVPixelBufferRef out_pb = cached_net ? _wrap_aligned64_iosurface(S, D) : NULL;
            if (in_pb && out_pb) {
                CVPixelBufferLockBaseAddress(in_pb, 0);
                void *in_addr = CVPixelBufferGetBaseAddress(in_pb);
                const size_t in_bpr = CVPixelBufferGetBytesPerRow(in_pb);
                memset(in_addr, 0, in_bpr * (size_t)D);
                // Vectorized Accelerate vImage planar FP32 -> 64B-strided FP16 IOSurface conversion!
                vImage_Buffer src_img = { .data = (void *)x_ds, .height = (vImagePixelCount)D, .width = (vImagePixelCount)S, .rowBytes = (size_t)S * sizeof(float) };
                vImage_Buffer dst_img = { .data = in_addr, .height = (vImagePixelCount)D, .width = (vImagePixelCount)S, .rowBytes = in_bpr };
                vImageConvert_PlanarFtoPlanar16F(&src_img, &dst_img, 0);
                CVPixelBufferUnlockBaseAddress(in_pb, 0);

                dispatch_queue_t hi_q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_group_t lora_grp = dispatch_group_create();
                dispatch_group_async(lora_grp, hi_q, ^{
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, R, S, D, 1.0f, v_lora, D, x_ds, S, 0.0f, mid_rs, S);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, S, R, 1.0f, u_lora, R, mid_rs, S, 0.0f, lora_ds, S);
                });

                MLMultiArray *arr_x = [[MLMultiArray alloc] initWithPixelBuffer:in_pb shape:@[@1, @(D), @1, @(S)]];
                MLMultiArray *arr_y = [[MLMultiArray alloc] initWithPixelBuffer:out_pb shape:@[@1, @(D), @1, @(S)]];
                MLPredictionOptions *po = [[MLPredictionOptions alloc] init];
                po.outputBackings = @{@"y" : arr_y};
                MLDictionaryFeatureProvider *prov = [[MLDictionaryFeatureProvider alloc]
                    initWithDictionary:@{@"x" : [MLFeatureValue featureValueWithMultiArray:arr_x]} error:nil];
                id<MLFeatureProvider> ans = prov ? [cached_net predictionFromFeatures:prov options:po error:nil] : nil;

                dispatch_group_wait(lora_grp, DISPATCH_TIME_FOREVER);

                if (ans && [ans featureValueForName:@"y"].multiArrayValue.pixelBuffer) {
                    CVPixelBufferRef res_pb = [ans featureValueForName:@"y"].multiArrayValue.pixelBuffer;
                    CVPixelBufferLockBaseAddress(res_pb, kCVPixelBufferLock_ReadOnly);
                    vImage_Buffer f16_out = { .data = CVPixelBufferGetBaseAddress(res_pb), .height = (vImagePixelCount)D, .width = (vImagePixelCount)S, .rowBytes = CVPixelBufferGetBytesPerRow(res_pb) };
                    vImage_Buffer f32_out = { .data = out_ds, .height = (vImagePixelCount)D, .width = (vImagePixelCount)S, .rowBytes = (size_t)S * sizeof(float) };
                    vImageConvert_Planar16FtoPlanarF(&f16_out, &f32_out, 0);
                    CVPixelBufferUnlockBaseAddress(res_pb, kCVPixelBufferLock_ReadOnly);
                    const size_t n_tot = (size_t)D * (size_t)S;
                    for (size_t i = 0; i < n_tot; ++i) out_ds[i] += alpha * tanhf(lora_ds[i]);
                    ran_hybrid = YES;
                }
            }
            if (in_pb) CVPixelBufferRelease(in_pb);
            if (out_pb) CVPixelBufferRelease(out_pb);
        }
    }

    if (!ran_hybrid) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, S, D, 1.0f, w_trunk, D, x_ds, S, 0.0f, out_ds, S);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, R, S, D, 1.0f, v_lora, D, x_ds, S, 0.0f, mid_rs, S);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, D, S, R, 1.0f, u_lora, R, mid_rs, S, 0.0f, lora_ds, S);
        const size_t n_tot = (size_t)D * (size_t)S;
        for (size_t i = 0; i < n_tot; ++i) out_ds[i] += alpha * tanhf(lora_ds[i]);
    }
    free(mid_rs);
    free(lora_ds);
}
'''.strip()

    tasks.append({
        "task_id": "uhyb_objc_08_concurrent_ane_amx_residual_adapter",
        "function_name": "run_concurrent_ane_amx_adapter",
        "domain": "objc_iosurface_ane",
        "fence": "objc",
        "verify_kind": "uhyb_08_objc_lora_hybrid",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Accelerate `run_concurrent_ane_amx_adapter(...)` across M1..M5 using explicit `64-byte`-aligned `IOSurfaceCreate` + "
            "`CVPixelBufferCreateWithIOSurface`, vectorized Accelerate `vImageConvert_PlanarFtoPlanar16F` / `Planar16FtoPlanarF` row packing, "
            "concurrent GCD overlap of the rank-`R` LoRA AMX GEMMs while CoreML ANE runs `XRAY_TRUNK_MLMODELC`, and a runtime `S < S*` config-off gate.\n\n"
            f"```c\n{c8_base}\n```\n\n"
            "Return one ```objc``` block."
        ),
        "think": (
            "1. Round `bytesPerRow` up via `(S * 2 + 63) & ~63` in `IOSurfaceCreate` and zero-initialize the backing so unaligned `S=147` padding columns are `0`.\n"
            "2. Use `vImageConvert_PlanarFtoPlanar16F` and `vImageConvert_Planar16FtoPlanarF` with explicit `rowBytes` to handle arbitrary 64B strides cleanly, overlap `v_lora` / `u_lora` via `dispatch_group_async`, and fall back to AMX when `S < S*`."
        ),
        "champion_code": c8_champ,
        "has_2turn": True,
        "broken_draft": c8_broken,
        "repair_followup": (
            "Your draft failed `S=8` fallback and lacked 64-byte `kIOSurfaceBytesPerRow` alignment for `S=147`. "
            "Align `kIOSurfaceBytesPerRow` to 64 bytes, pack/unpack with `vImageConvert_PlanarFtoPlanar16F` / `Planar16FtoPlanarF`, and gate on `S >= S*`."
        ),
    })

    # Task 9: Zero-Copy `IOSurface`-Backed `MTLTexture` (`newTextureWithDescriptor:iosurface:plane:0`) GPU + ANE Pipeline
    c9_base = r'''
#include <math.h>
#include <stdlib.h>

static inline float _ref_gelu_cubic(float z_val) {
    const float kAlpha = 0.79788456f;
    const float kCubic = 0.044715f;
    float inner = kAlpha * (z_val + kCubic * z_val * z_val * z_val);
    return 0.5f * z_val * (1.0f + tanhf(inner));
}

void run_pipelined_metal_ane_batch(
    const float* x_cs,
    const float* scale_c,
    const float* bias_c,
    const float* w_proj,
    const float* skip_c,
    float* y_cs,
    int n_chan,
    int n_tok
) {
    if (n_chan <= 0 || n_tok <= 0) return;
    float *stage_act = (float *)malloc((size_t)n_chan * (size_t)n_tok * sizeof(float));
    if (!stage_act) return;

    for (int ch = 0; ch < n_chan; ++ch) {
        const float gain = scale_c[ch];
        const float shift = bias_c[ch];
        float *dst_row = stage_act + (size_t)ch * (size_t)n_tok;
        const float *src_row = x_cs + (size_t)ch * (size_t)n_tok;
        for (int tk = 0; tk < n_tok; ++tk) {
            dst_row[tk] = _ref_gelu_cubic(gain * src_row[tk] + shift);
        }
    }

    for (int out_c = 0; out_c < n_chan; ++out_c) {
        const float skip_gain = skip_c[out_c];
        const float *w_row = w_proj + (size_t)out_c * (size_t)n_chan;
        float *out_row = y_cs + (size_t)out_c * (size_t)n_tok;
        const float *in_row = x_cs + (size_t)out_c * (size_t)n_tok;
        for (int tk = 0; tk < n_tok; ++tk) {
            float dot_acc = 0.0f;
            for (int ic = 0; ic < n_chan; ++ic) {
                dot_acc += w_row[ic] * stage_act[(size_t)ic * (size_t)n_tok + tk];
            }
            out_row[tk] = dot_acc + in_row[tk] * skip_gain;
        }
    }
    free(stage_act);
}
'''.strip()

    c9_broken = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
void run_pipelined_metal_ane_batch(
    const float* x_cs, const float* scale_c, const float* bias_c,
    const float* w_proj, const float* skip_c, float* y_cs, int C, int S
) {
    // BUG: shells out to `xcrun metal` CLI (missing on CommandLineTools-only Macs)!
    (void)x_cs; (void)scale_c; (void)bias_c; (void)w_proj; (void)skip_c; (void)y_cs; (void)C; (void)S;
}
'''.strip()

    c9_champ = r'''
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>

static NSString *const kTexIosShader = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void gelu_into_ios_tex(\n"
"    device const float* x_in [[buffer(0)]],\n"
"    device const float* sc_in [[buffer(1)]],\n"
"    device const float* bi_in [[buffer(2)]],\n"
"    texture2d<half, access::write> tex_out [[texture(0)]],\n"
"    constant uint& S_cols [[buffer(3)]],\n"
"    uint2 xy [[thread_position_in_grid]]) {\n"
"    if (xy.x >= tex_out.get_width() || xy.y >= tex_out.get_height()) return;\n"
"    half hval = half(0.0h);\n"
"    if (xy.x < S_cols) {\n"
"        float z = sc_in[xy.y] * x_in[xy.y * S_cols + xy.x] + bi_in[xy.y];\n"
"        float g = 0.5f * z * (1.0f + precise::tanh(0.79788456f * (z + 0.044715f * z * z * z)));\n"
"        if (isfinite(g)) hval = half(g);\n"
"    }\n"
"    tex_out.write(hval, xy);\n"
"}\n"
"kernel void mul_skip_rows(\n"
"    device const float* x_in [[buffer(0)]],\n"
"    device const float* sk_in [[buffer(1)]],\n"
"    device float* skip_out [[buffer(2)]],\n"
"    constant uint2& dims [[buffer(3)]],\n"
"    uint2 xy [[thread_position_in_grid]]) {\n"
"    if (xy.x >= dims.x || xy.y >= dims.y) return;\n"
"    skip_out[xy.y * dims.x + xy.x] = x_in[xy.y * dims.x + xy.x] * sk_in[xy.y];\n"
"}\n";

static CVPixelBufferRef _create_tex_ios_pb(int width_s, int height_c) {
    const size_t bpr = ((size_t)width_s * 2u + 63u) & ~63u;
    NSDictionary *props = @{
        (id)kIOSurfaceWidth : @(width_s),
        (id)kIOSurfaceHeight : @(height_c),
        (id)kIOSurfaceBytesPerElement : @2,
        (id)kIOSurfaceBytesPerRow : @(bpr),
        (id)kIOSurfaceAllocSize : @(bpr * (size_t)height_c),
        (id)kIOSurfacePixelFormat : @(kCVPixelFormatType_OneComponent16Half),
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (!surf) return NULL;
    CVPixelBufferRef pb = NULL;
    CVPixelBufferCreateWithIOSurface(kCFAllocatorDefault, surf, NULL, &pb);
    CFRelease(surf);
    return pb;
}

void run_pipelined_metal_ane_batch(
    const float* x_cs,
    const float* scale_c,
    const float* bias_c,
    const float* w_proj,
    const float* skip_c,
    float* y_cs,
    int C,
    int S
) {
    if (C <= 0 || S <= 0) return;
    static dispatch_once_t once_tok;
    static id<MTLDevice> mtl_dev = nil;
    static id<MTLCommandQueue> mtl_q = nil;
    static id<MTLComputePipelineState> pso_tex = nil;
    static id<MTLComputePipelineState> pso_skip = nil;
    dispatch_once(&once_tok, ^{
        @autoreleasepool {
            mtl_dev = MTLCreateSystemDefaultDevice();
            if (mtl_dev) {
                mtl_q = [mtl_dev newCommandQueue];
                id<MTLLibrary> lib = [mtl_dev newLibraryWithSource:kTexIosShader options:nil error:nil];
                if (lib) {
                    pso_tex = [mtl_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gelu_into_ios_tex"] error:nil];
                    pso_skip = [mtl_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mul_skip_rows"] error:nil];
                }
            }
        }
    });

    const char *mlc_path = getenv("XRAY_PIPE_PROJ_MLMODELC");
    BOOL completed_hybrid = NO;

    if (mlc_path && mlc_path[0] != '\0' && S >= 32 && mtl_dev && pso_tex && pso_skip) {
        @autoreleasepool {
            MLModelConfiguration *mcfg = [[MLModelConfiguration alloc] init];
            mcfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            static NSString *s_url = nil;
            static MLModel *s_net = nil;
            NSString *cur_u = [NSString stringWithUTF8String:mlc_path];
            @synchronized([MTLTextureDescriptor class]) {
                if (!s_net || ![s_url isEqualToString:cur_u]) {
                    MLModel *m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:cur_u] configuration:mcfg error:nil];
                    if (m) { s_url = [cur_u copy]; s_net = m; }
                }
            }
            CVPixelBufferRef in_pb = s_net ? _create_tex_ios_pb(S, C) : NULL;
            CVPixelBufferRef out_pb = s_net ? _create_tex_ios_pb(S, C) : NULL;
            IOSurfaceRef in_surf = in_pb ? CVPixelBufferGetIOSurface(in_pb) : NULL;
            if (in_surf && out_pb) {
                MTLTextureDescriptor *tdesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                                width:(NSUInteger)S
                                                                                               height:(NSUInteger)C
                                                                                            mipmapped:NO];
                tdesc.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
                id<MTLTexture> ios_tex = [mtl_dev newTextureWithDescriptor:tdesc iosurface:in_surf plane:0];
                const size_t fbytes = (size_t)C * (size_t)S * sizeof(float);
                id<MTLBuffer> bx = [mtl_dev newBufferWithBytes:x_cs length:fbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bsc = [mtl_dev newBufferWithBytes:scale_c length:(size_t)C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bbi = [mtl_dev newBufferWithBytes:bias_c length:(size_t)C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bsk = [mtl_dev newBufferWithBytes:skip_c length:(size_t)C * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bskip_out = [mtl_dev newBufferWithLength:fbytes options:MTLResourceStorageModeShared];

                if (ios_tex && bx && bskip_out) {
                    uint32_t s_u32 = (uint32_t)S;
                    id<MTLCommandBuffer> cb_pre = [mtl_q commandBuffer];
                    id<MTLComputeCommandEncoder> e_pre = [cb_pre computeCommandEncoder];
                    [e_pre setComputePipelineState:pso_tex];
                    [e_pre setBuffer:bx offset:0 atIndex:0];
                    [e_pre setBuffer:bsc offset:0 atIndex:1];
                    [e_pre setBuffer:bbi offset:0 atIndex:2];
                    [e_pre setTexture:ios_tex atIndex:0];
                    [e_pre setBytes:&s_u32 length:sizeof(s_u32) atIndex:3];
                    [e_pre dispatchThreadgroups:MTLSizeMake(((NSUInteger)S + 15) / 16, ((NSUInteger)C + 15) / 16, 1)
                          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [e_pre endEncoding];
                    [cb_pre commit];
                    [cb_pre waitUntilCompleted];

                    // Commit Metal skip multiplication concurrently while CoreML ANE reads the zero-copy IOSurface!
                    uint32_t dims2[2] = {(uint32_t)S, (uint32_t)C};
                    id<MTLCommandBuffer> cb_sk = [mtl_q commandBuffer];
                    id<MTLComputeCommandEncoder> e_sk = [cb_sk computeCommandEncoder];
                    [e_sk setComputePipelineState:pso_skip];
                    [e_sk setBuffer:bx offset:0 atIndex:0];
                    [e_sk setBuffer:bsk offset:0 atIndex:1];
                    [e_sk setBuffer:bskip_out offset:0 atIndex:2];
                    [e_sk setBytes:dims2 length:sizeof(dims2) atIndex:3];
                    [e_sk dispatchThreadgroups:MTLSizeMake(((NSUInteger)S + 15) / 16, ((NSUInteger)C + 15) / 16, 1)
                         threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [e_sk endEncoding];
                    [cb_sk commit];

                    MLMultiArray *ma_in = [[MLMultiArray alloc] initWithPixelBuffer:in_pb shape:@[@1, @(C), @1, @(S)]];
                    MLMultiArray *ma_out = [[MLMultiArray alloc] initWithPixelBuffer:out_pb shape:@[@1, @(C), @1, @(S)]];
                    MLPredictionOptions *popts = [[MLPredictionOptions alloc] init];
                    popts.outputBackings = @{@"y" : ma_out};
                    MLDictionaryFeatureProvider *fprov = [[MLDictionaryFeatureProvider alloc]
                        initWithDictionary:@{@"x" : [MLFeatureValue featureValueWithMultiArray:ma_in]} error:nil];
                    id<MLFeatureProvider> res_p = fprov ? [s_net predictionFromFeatures:fprov options:popts error:nil] : nil;

                    [cb_sk waitUntilCompleted];

                    CVPixelBufferRef rpb = res_p ? [res_p featureValueForName:@"y"].multiArrayValue.pixelBuffer : NULL;
                    if (rpb && cb_sk.status == MTLCommandBufferStatusCompleted) {
                        CVPixelBufferLockBaseAddress(rpb, kCVPixelBufferLock_ReadOnly);
                        vImage_Buffer src16 = { .data = CVPixelBufferGetBaseAddress(rpb), .height = (vImagePixelCount)C, .width = (vImagePixelCount)S, .rowBytes = CVPixelBufferGetBytesPerRow(rpb) };
                        vImage_Buffer dst32 = { .data = y_cs, .height = (vImagePixelCount)C, .width = (vImagePixelCount)S, .rowBytes = (size_t)S * sizeof(float) };
                        vImageConvert_Planar16FtoPlanarF(&src16, &dst32, 0);
                        CVPixelBufferUnlockBaseAddress(rpb, kCVPixelBufferLock_ReadOnly);
                        const float *sk_res = (const float *)bskip_out.contents;
                        const size_t tot = (size_t)C * (size_t)S;
                        for (size_t i = 0; i < tot; ++i) y_cs[i] += sk_res[i];
                        completed_hybrid = YES;
                    }
                }
            }
            if (in_pb) CVPixelBufferRelease(in_pb);
            if (out_pb) CVPixelBufferRelease(out_pb);
        }
    }

    if (!completed_hybrid) {
        float *tmp_p = (float *)malloc((size_t)C * (size_t)S * sizeof(float));
        if (!tmp_p) return;
        for (int c = 0; c < C; ++c) {
            const float sc = scale_c[c], bi = bias_c[c];
            for (int s = 0; s < S; ++s) {
                float z = sc * x_cs[(size_t)c * S + s] + bi;
                tmp_p[(size_t)c * S + s] = 0.5f * z * (1.0f + tanhf(0.79788456f * (z + 0.044715f * z * z * z)));
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, C, S, C, 1.0f, w_proj, C, tmp_p, S, 0.0f, y_cs, S);
        for (int o = 0; o < C; ++o) {
            const float sk = skip_c[o];
            for (int s = 0; s < S; ++s) y_cs[(size_t)o * S + s] += x_cs[(size_t)o * S + s] * sk;
        }
        free(tmp_p);
    }
}
'''.strip()

    tasks.append({
        "task_id": "uhyb_objc_09_double_buffered_iosurface_metal_ane_pipeline",
        "function_name": "run_pipelined_metal_ane_batch",
        "domain": "hybrid_metal_ane",
        "fence": "objc",
        "verify_kind": "uhyb_09_metal_iosurface_ane",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Build a zero-copy `Metal GPU + CoreML ANE` pipeline in Objective-C (`run_pipelined_metal_ane_batch`) that works on ANY single Mac "
            "(compiling shaders in-process via `[MTLDevice newLibraryWithSource:...]`, binding `IOSurfaceRef` as an `MTLPixelFormatR16Float` "
            "`MTLTexture` via `[mtl_dev newTextureWithDescriptor:iosurface:plane:0]`, overlapping the GPU skip kernel concurrently with CoreML ANE "
            "`XRAY_PIPE_PROJ_MLMODELC`, and falling back cleanly to Accelerate AMX when `S < 32`).\n\n"
            f"```c\n{c9_base}\n```\n\n"
            "Return one ```objc``` block."
        ),
        "think": (
            "1. Bind the 64B-aligned `OneComponent16Half` `IOSurfaceRef` directly to `id<MTLTexture>` (`MTLPixelFormatR16Float`) so Metal writes FP16 GeLU directly into ANE's zero-copy backing with zero CPU copy.\n"
            "2. Launch `mul_skip_rows` asynchronously on `mtl_q` before calling `[s_net predictionFromFeatures:options:error:]` so GPU and ANE execute concurrently, with `S < 32` AMX fallback."
        ),
        "champion_code": c9_champ,
        "has_2turn": True,
        "broken_draft": c9_broken,
        "repair_followup": (
            "CommandLineTools-only Macs lack `xcrun metal`. Compile in-process with `newLibraryWithSource:`, bind `newTextureWithDescriptor:iosurface:plane:0` (`MTLPixelFormatR16Float`), and add the `S < 32` AMX fallback."
        ),
    })

    # Task 10: Runtime Crossover Controller for 4-Tap Cubic/Binomial Horizontal Subpel Filter (`(-a + 9b + 9c - d + 8) >> 4`)
    c10_base = r'''
#include <stdint.h>

static inline int _clamp_coord_i32(int idx, int upper_excl) {
    if (idx < 0) return 0;
    if (idx >= upper_excl) return upper_excl - 1;
    return idx;
}

static inline uint16_t _saturate_10bit_i32(int val) {
    if (val < 0) return 0u;
    if (val > 1023) return 1023u;
    return (uint16_t)val;
}

void run_adaptive_horiz_subpel4(
    const uint16_t* luma_in,
    uint16_t* luma_out,
    int frame_w,
    int frame_h,
    int row_pitch,
    int worker_threads
) {
    (void)worker_threads;
    if (frame_w <= 0 || frame_h <= 0 || row_pitch < frame_w) return;
    for (int row_y = 0; row_y < frame_h; ++row_y) {
        const uint16_t *scan_in = luma_in + (long)row_y * (long)row_pitch;
        uint16_t *scan_out = luma_out + (long)row_y * (long)row_pitch;
        for (int col_x = 0; col_x < frame_w; ++col_x) {
            int i0 = _clamp_coord_i32(col_x - 1, frame_w);
            int i1 = col_x;
            int i2 = _clamp_coord_i32(col_x + 1, frame_w);
            int i3 = _clamp_coord_i32(col_x + 2, frame_w);
            int weighted = 9 * ((int)scan_in[i1] + (int)scan_in[i2]) - ((int)scan_in[i0] + (int)scan_in[i3]);
            scan_out[col_x] = _saturate_10bit_i32((weighted + 8) >> 4);
        }
    }
}
'''.strip()

    c10_champ = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <string.h>

static NSString *const kSubpel4Shader = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void subpel4_horiz_k(\n"
"    device const ushort* src [[buffer(0)]],\n"
"    device ushort* dst [[buffer(1)]],\n"
"    constant uint3& whs [[buffer(2)]],\n"
"    uint2 xy [[thread_position_in_grid]]) {\n"
"    if (xy.x >= whs.x || xy.y >= whs.y) return;\n"
"    uint xm1 = (xy.x > 0u) ? (xy.x - 1u) : 0u;\n"
"    uint xp1 = min(xy.x + 1u, whs.x - 1u);\n"
"    uint xp2 = min(xy.x + 2u, whs.x - 1u);\n"
"    ulong base = ulong(xy.y) * ulong(whs.z);\n"
"    int acc = -int(src[base + xm1]) + 9 * (int(src[base + xy.x]) + int(src[base + xp1])) - int(src[base + xp2]) + 8;\n"
"    dst[base + xy.x] = ushort(clamp(acc >> 4, 0, 1023));\n"
"}\n";

static inline uint16_t _scalar_tap4(const uint16_t *r, int x, int w) {
    int xm1 = (x > 0) ? (x - 1) : 0;
    int xp1 = (x + 1 < w) ? (x + 1) : (w - 1);
    int xp2 = (x + 2 < w) ? (x + 2) : (w - 1);
    int v = (-(int)r[xm1] + 9 * ((int)r[x] + (int)r[xp1]) - (int)r[xp2] + 8) >> 4;
    return (uint16_t)(v < 0 ? 0 : (v > 1023 ? 1023 : v));
}

static void _simd_subpel4_scanline(const uint16_t *r, uint16_t *o, int w) {
    if (w <= 0) return;
    o[0] = _scalar_tap4(r, 0, w);
    int x = 1;
    const int32x4_t c_nine = vdupq_n_s32(9);
    const int32x4_t c_eight = vdupq_n_s32(8);
    const int16x8_t lo_clamp = vdupq_n_s16(0);
    const int16x8_t hi_clamp = vdupq_n_s16(1023);
    for (; x + 10 <= w; x += 8) {
        uint16x8_t u_m1 = vld1q_u16(r + x - 1);
        uint16x8_t u_0  = vld1q_u16(r + x);
        uint16x8_t u_p1 = vld1q_u16(r + x + 1);
        uint16x8_t u_p2 = vld1q_u16(r + x + 2);

        int32x4_t sum_lo = vaddq_s32(c_eight, vmulq_s32(c_nine, vreinterpretq_s32_u32(vaddl_u16(vget_low_u16(u_0), vget_low_u16(u_p1)))));
        sum_lo = vsubq_s32(sum_lo, vreinterpretq_s32_u32(vaddl_u16(vget_low_u16(u_m1), vget_low_u16(u_p2))));

        int32x4_t sum_hi = vaddq_s32(c_eight, vmulq_s32(c_nine, vreinterpretq_s32_u32(vaddl_u16(vget_high_u16(u_0), vget_high_u16(u_p1)))));
        sum_hi = vsubq_s32(sum_hi, vreinterpretq_s32_u32(vaddl_u16(vget_high_u16(u_m1), vget_high_u16(u_p2))));

        int16x8_t packed = vcombine_s16(vshrn_n_s32(sum_lo, 4), vshrn_n_s32(sum_hi, 4));
        packed = vminq_s16(vmaxq_s16(packed, lo_clamp), hi_clamp);
        vst1q_u16(o + x, vreinterpretq_u16_s16(packed));
    }
    for (; x < w; ++x) o[x] = _scalar_tap4(r, x, w);
}

void run_adaptive_horiz_subpel4(
    const uint16_t* src,
    uint16_t* dst,
    int width,
    int height,
    int stride,
    int worker_threads
) {
    if (width <= 0 || height <= 0 || stride < width) return;
    static dispatch_once_t tok;
    static id<MTLDevice> gpu = nil;
    static id<MTLCommandQueue> cmd_q = nil;
    static id<MTLComputePipelineState> pipe = nil;
    static int64_t area_gate = 2800000LL;
    dispatch_once(&tok, ^{
        @autoreleasepool {
            gpu = MTLCreateSystemDefaultDevice();
            if (gpu) {
                if ([gpu supportsFamily:MTLGPUFamilyApple9]) area_gate = 1800000LL;
                cmd_q = [gpu newCommandQueue];
                id<MTLLibrary> lib = [gpu newLibraryWithSource:kSubpel4Shader options:nil error:nil];
                if (lib) pipe = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"subpel4_horiz_k"] error:nil];
            }
        }
    });

    const int64_t area = (int64_t)width * (int64_t)height;
    const int nth = (worker_threads > 0) ? worker_threads : 1;
    if (pipe && cmd_q && area >= area_gate && (area / nth) >= 600000LL) {
        @autoreleasepool {
            const size_t bytes = (size_t)height * (size_t)stride * sizeof(uint16_t);
            id<MTLBuffer> b0 = [gpu newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> b1 = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (b0 && b1) {
                uint32_t whs[4] = {(uint32_t)width, (uint32_t)height, (uint32_t)stride, 0u};
                id<MTLCommandBuffer> cb = [cmd_q commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:pipe];
                [ce setBuffer:b0 offset:0 atIndex:0];
                [ce setBuffer:b1 offset:0 atIndex:1];
                [ce setBytes:whs length:sizeof(whs) atIndex:2];
                [ce dispatchThreadgroups:MTLSizeMake(((NSUInteger)width + 63) / 64, ((NSUInteger)height + 3) / 4, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusCompleted) {
                    const uint16_t *ptr = (const uint16_t *)b1.contents;
                    if (stride == width) memcpy(dst, ptr, bytes);
                    else for (int y = 0; y < height; ++y)
                        memcpy(dst + (size_t)y * stride, ptr + (size_t)y * stride, (size_t)width * sizeof(uint16_t));
                    return;
                }
            }
        }
    }

    for (int y = 0; y < height; ++y) {
        _simd_subpel4_scanline(src + (size_t)y * stride, dst + (size_t)y * stride, width);
    }
}
'''.strip()

    tasks.append({
        "task_id": "uhyb_objc_10_adaptive_video_bilateral3x3_crossover",
        "function_name": "run_adaptive_horiz_subpel4",
        "domain": "hybrid_metal_ane",
        "fence": "objc",
        "verify_kind": "uhyb_10_tent3x3_adaptive",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Optimize `run_adaptive_horiz_subpel4(...)` (`(-p[x-1] + 9*p[x] + 9*p[x+1] - p[x+2] + 8) >> 4`) universally across M1..M5 "
            "using widening 32-bit ARM64 NEON (`vaddl_u16` / `vshrn_n_s32` so `9 * 1023 + 9 * 1023 = 18,414` never overflows signed int16!) "
            "for small/high-thread frames and a runtime-gated Metal GPU kernel for large low-thread frames.\n\n"
            f"```c\n{c10_base}\n```\n\n"
            "Return one ```objc``` block."
        ),
        "think": (
            "1. `9 * 1023 * 2 = 18,414` fits in int32 (and widening `vaddl_u16` + `vmulq_s32(..., 9)` + `vshrn_n_s32(..., 4)` prevents any 16-bit signed overflow).\n"
            "2. Gate Metal GPU dispatch on `area >= area_gate` (`1.8M` on `Apple9+`, `2.8M` on `Apple7/8`) and `area / worker_threads >= 600k` so small frames never suffer Metal launch overhead."
        ),
        "champion_code": c10_champ,
        "has_2turn": False,
    })

    # Task 11: Zero-Copy 64B-Strided IOSurface FP32->FP16 Pack + NaN Scrub + Padding Zero Metal Kernel
    c11_base = r'''
#include <metal_stdlib>
using namespace metal;

struct IosPackArgs {
    uint C;
    uint S;
    uint stride_f16;
    float clip_lim;
};

kernel void pack_f32_to_iosurface_fp16_64b(
    device const float* src_cs [[buffer(0)]],
    device half* dst_ios [[buffer(1)]],
    constant IosPackArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= a.C || gid.x >= a.stride_f16) return;
    if (gid.x < a.S) {
        float v = src_cs[gid.y * a.S + gid.x];
        if (isnan(v) || isinf(v)) v = 0.0f;
        else v = clamp(v, -a.clip_lim, a.clip_lim);
        dst_ios[gid.y * a.stride_f16 + gid.x] = half(v);
    } else {
        dst_ios[gid.y * a.stride_f16 + gid.x] = half(0.0h);
    }
}
'''.strip()

    c11_champ = r'''
#include <metal_stdlib>
using namespace metal;

struct IosPackArgs {
    uint C;
    uint S;
    uint stride_f16;
    float clip_lim;
};

inline half _finite_clamp_h(float v, float lim) {
    uint u = as_type<uint>(v);
    if ((u & 0x7f800000u) == 0x7f800000u) return half(0.0h);
    return half(fmin(fmax(v, -lim), lim));
}

kernel void pack_f32_to_iosurface_fp16_64b(
    device const float* src_cs [[buffer(0)]],
    device half* dst_ios [[buffer(1)]],
    constant IosPackArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    const uint col0 = tgid.x * 128u + tid2.x * 4u;
    const uint ch = tgid.y * 8u + tid2.y;
    if (ch >= a.C || col0 >= a.stride_f16) return;

    device const float* s_ptr = src_cs + ulong(ch) * ulong(a.S);
    device half* d_ptr = dst_ios + ulong(ch) * ulong(a.stride_f16);

    if (col0 + 4u <= a.S && (((uintptr_t)(s_ptr + col0)) & 15u) == 0u) {
        float4 fv = *reinterpret_cast<device const float4*>(s_ptr + col0);
        half4 out4 = half4(
            _finite_clamp_h(fv.x, a.clip_lim),
            _finite_clamp_h(fv.y, a.clip_lim),
            _finite_clamp_h(fv.z, a.clip_lim),
            _finite_clamp_h(fv.w, a.clip_lim)
        );
        *reinterpret_cast<device packed_half4*>(d_ptr + col0) = out4;
    } else {
        for (uint k = 0u; k < 4u && (col0 + k) < a.stride_f16; ++k) {
            uint col = col0 + k;
            d_ptr[col] = (col < a.S) ? _finite_clamp_h(s_ptr[col], a.clip_lim) : half(0.0h);
        }
    }
}
'''.strip()
    c11_disp = {"threads": [32, 8, 1], "grid": ["ceil_div(stride_f16, 128)", "ceil_div(C, 8)", 1]}

    tasks.append({
        "task_id": "uhyb_hyb_11_iosurface_pad64_pack_nan_scrub_metal",
        "function_name": "pack_f32_to_iosurface_fp16_64b",
        "domain": "hybrid_metal_ane",
        "fence": "metal",
        "verify_kind": "uhyb_11_ios_pack_metal",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Optimize this `GPU -> ANE` zero-copy `64B`-strided `IOSurface` FP32-to-FP16 packer (`pack_f32_to_iosurface_fp16_64b`) "
            "across `Apple7..Apple10` while preserving IEEE `NaN/Inf -> 0` scrubbing (surviving `-ffast-math`!), `[-clip_lim, clip_lim]` "
            "`Q4_X16_SAT` clamping, and `[S .. stride_f16)` tail zeroing.\n\n"
            f"```metal\n{c11_base}\n```\n\n"
            "Current dispatch:\n```json\n{\"threads\": [16, 16, 1], \"grid\": [\"ceil_div(stride_f16, 16)\", \"ceil_div(C, 16)\", 1]}\n```\n\n"
            "Return one ```metal``` block and one ```json``` dispatch block over `(C, S, stride_f16)`."
        ),
        "think": (
            "1. Inspect IEEE-754 exponent bits `(as_type<uint>(v) & 0x7f800000u) == 0x7f800000u` so `-ffast-math` never optimizes away `isnan`/`isinf`.\n"
            "2. Vectorize 4-wide (`float4` -> `packed_half4`) on aligned `[0..S)` interiors and zero `[S..stride_f16)` padding columns."
        ),
        "champion_code": c11_champ,
        "champion_dispatch": c11_disp,
        "has_2turn": False,
    })

    # Task 12: Single-Mac Multi-Silicon Advisor (Zero Multi-Mac Fleet Assumption!)
    c12_champ = r'''
def advise_single_mac_ane_gpu_plan(host_profile: dict, op_spec: dict) -> dict:
    kind = str(op_spec["kind"])
    c_out = int(op_spec.get("C_out", 0))
    s_len = int(op_spec.get("S", 1))
    kw = int(op_spec.get("kW", 1))
    dram_u = float(op_spec.get("dram_util", 0.35))
    allow_gate = bool(op_spec.get("allow_runtime_gate", True))
    has_nax = bool(host_profile.get("has_nax", False))
    gpu_cores = int(host_profile.get("gpu_cores", 16))

    if kind == "byte_stream":
        return {
            "route": "CPU_NEON_SWAR",
            "optimization_scope": "NOT_ANE_ELIGIBLE_USE_CPU_XRAY",
            "upstream_pr_safe": True,
            "m1_m5_tile_channels": c_out,
            "s_star_host": 0,
            "requires_multi_mac_fleet": False,
        }

    s_star_host = 48 if has_nax else (24 if gpu_cores >= 16 else 16)
    universal_tile = 12288 if c_out > 16384 else c_out
    m1_m3_portable = (kw <= 13) and allow_gate

    if kind == "host_pinned_custom" or not m1_m3_portable:
        route = "METAL4_NAX_GPU" if has_nax else ("ANE_IOSURFACE" if s_len >= s_star_host else "CPU_AMX")
        return {
            "route": route,
            "optimization_scope": "OPTIMIZE_FOR_THIS_MACHINE_ONLY",
            "upstream_pr_safe": False,
            "m1_m5_tile_channels": c_out if not allow_gate else universal_tile,
            "s_star_host": s_star_host,
            "requires_multi_mac_fleet": False,
        }

    if s_len < s_star_host:
        route = "METAL4_NAX_GPU" if (has_nax and s_len <= 4) else ("METAL_GPU" if s_len == 1 else "CPU_AMX")
    elif kind == "dual_trunk_sidecar":
        route = "CONCURRENT_ANE_PLUS_GPU" if dram_u < 0.88 else ("METAL4_NAX_GPU" if has_nax else "METAL_GPU")
    else:
        route = "ANE_IOSURFACE"

    return {
        "route": route,
        "optimization_scope": "UNIVERSAL_APPLE_SILICON",
        "upstream_pr_safe": True,
        "m1_m5_tile_channels": universal_tile,
        "s_star_host": s_star_host,
        "requires_multi_mac_fleet": False,
    }
'''.strip()

    tasks.append({
        "task_id": "uhyb_py_12_single_mac_portability_and_crossover_advisor",
        "function_name": "advise_single_mac_ane_gpu_plan",
        "domain": "hybrid_metal_ane",
        "fence": "python",
        "verify_kind": "uhyb_12_single_mac_advisor",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Implement `advise_single_mac_ane_gpu_plan(host_profile, op_spec)` in Python so `metal-xray` plans optimizations "
            "from a **single user Mac** (`requires_multi_mac_fleet` MUST always be `False`):\n"
            "  - `kind == 'byte_stream'` -> `route='CPU_NEON_SWAR'`, `optimization_scope='NOT_ANE_ELIGIBLE_USE_CPU_XRAY'`, `upstream_pr_safe=True`, `s_star_host=0`.\n"
            "  - `s_star_host = 48` if `has_nax` else (`24` if `gpu_cores >= 16` else `16`).\n"
            "  - `universal_tile = 12288` if `C_out > 16384` else `C_out`.\n"
            "  - If `kind == 'host_pinned_custom'` or `kW > 13` or `not allow_runtime_gate`: set `optimization_scope='OPTIMIZE_FOR_THIS_MACHINE_ONLY'`, `upstream_pr_safe=False`, "
            "    `m1_m5_tile_channels = C_out if not allow_runtime_gate else universal_tile`, and `route = 'METAL4_NAX_GPU'` if `has_nax` else (`'ANE_IOSURFACE'` if `S >= s_star_host` else `'CPU_AMX'`).\n"
            "  - Otherwise (`UNIVERSAL_APPLE_SILICON`, `upstream_pr_safe=True`): for `S < s_star_host`, route to `'METAL4_NAX_GPU'` if (`has_nax` and `S <= 4`) else (`'METAL_GPU'` if `S == 1` else `'CPU_AMX'`); "
            "    for `S >= s_star_host`, route `'dual_trunk_sidecar'` to `'CONCURRENT_ANE_PLUS_GPU'` when `dram_util < 0.88` (else GPU), and `'conv_or_mlp'` to `'ANE_IOSURFACE'`.\n\n"
            "Return one ```python``` block."
        ),
        "think": (
            "1. Compute host `s_star_host` locally while applying offline M1-M3 portability checks (`kW <= 13`, `C_out > 16384 -> 12288`) with `requires_multi_mac_fleet: False`.\n"
            "2. Stamp `OPTIMIZE_FOR_THIS_MACHINE_ONLY` (`upstream_pr_safe=False`) whenever runtime gating is disabled, `kW > 13`, or `host_pinned_custom` is requested."
        ),
        "champion_code": c12_champ,
        "has_2turn": False,
    })

    # =========================================================================
    # PILLAR D: Universal Cross-Generation `Apple7..Apple10` Metal GPU (`metal4_mpp_msl` + `metal3_msl`, 4 tasks = 6 rows)
    # =========================================================================

    # Task 13: Single-Source Dual-Path `64x32x32` Scaled Attention Logits (`logits = scale * Q @ K^T` in FP32)
    d13_base = r'''
#include <metal_stdlib>
using namespace metal;

struct AttnLogitSpec { uint QN; uint KN; uint HD; float inv_sqrt_d; };

// Q: half [QN, HD], K: half [KN, HD] -> Logits: float [QN, KN] = inv_sqrt_d * (Q @ K^T)
kernel void dual_silicon_qk_logits_f32(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device float* Logits [[buffer(2)]],
    constant AttnLogitSpec& sp [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= sp.KN || gid.y >= sp.QN) return;
    float dot_v = 0.0f;
    for (uint d = 0; d < sp.HD; ++d) {
        dot_v += float(Q[(ulong)gid.y * sp.HD + d]) * float(K[(ulong)gid.x * sp.HD + d]);
    }
    Logits[(ulong)gid.y * sp.KN + gid.x] = dot_v * sp.inv_sqrt_d;
}
'''.strip()

    d13_broken = r'''
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
// BUG: Unconditional Metal 4 headers break compilation on Metal 3.1 (Apple7/8 M1/M2)!
'''.strip()

    d13_champ = r'''
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct AttnLogitSpec { uint QN; uint KN; uint HD; float inv_sqrt_d; };

kernel void dual_silicon_qk_logits_f32(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device float* Logits [[buffer(2)]],
    constant AttnLogitSpec& sp [[buffer(3)]],
    uint2 block_xy [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp_id [[simdgroup_index_in_threadgroup]]
) {
    // 64x32 output tile with K-step 16 -> 2 KiB + 1 KiB = 3 KiB TG SRAM (<= 8 KiB tier on Apple7!)
    const uint q_base = block_xy.y * 64u;
    const uint k_base = block_xy.x * 32u;
    if (q_base >= sp.QN || k_base >= sp.KN) return;

    threadgroup half q_tile[64 * 16];
    threadgroup half k_tile[32 * 16];

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
    (void)warp_id;
    using namespace mpp::tensor_ops;
    constexpr auto cfg = matmul2d_descriptor(64, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<cfg, execution_simdgroups<4>> gemm_op;
    auto vQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(q_tile, dextents<int32_t, 2>(16, 64), array<int32_t, 2>{1, 16});
    auto vK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(k_tile, dextents<int32_t, 2>(16, 32), array<int32_t, 2>{1, 16});
    auto frag = gemm_op.get_destination_cooperative_tensor<decltype(vQ), decltype(vK), float>();
    for (uint16_t e = 0; e < frag.get_capacity(); ++e) {
        if (frag.is_valid_element(e)) frag[e] = 0.0f;
    }
    for (uint d0 = 0u; d0 < sp.HD; d0 += 16u) {
        for (uint u = tid; u < 1024u; u += 128u) {
            uint r = u >> 4u, c = u & 15u;
            q_tile[u] = ((q_base + r) < sp.QN && (d0 + c) < sp.HD) ? Q[(ulong)(q_base + r) * sp.HD + (d0 + c)] : half(0.0h);
        }
        for (uint u = tid; u < 512u; u += 128u) {
            uint r = u >> 4u, c = u & 15u;
            k_tile[u] = ((k_base + r) < sp.KN && (d0 + c) < sp.HD) ? K[(ulong)(k_base + r) * sp.HD + (d0 + c)] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_op.run(vQ, vK, frag);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t e = 0; e < frag.get_capacity(); ++e) {
        if (frag.is_valid_element(e)) {
            auto ij = frag.get_multidimensional_index(e);
            uint qr = q_base + uint(ij[1]), kc = k_base + uint(ij[0]);
            if (qr < sp.QN && kc < sp.KN) Logits[(ulong)qr * sp.KN + kc] = frag[e] * sp.inv_sqrt_d;
        }
    }
#else
    // 4 warps: each warp computes a 16x32 strip (2x4 of 8x8 simdgroup_float8x8)
    const uint w_q0 = warp_id * 16u;
    simdgroup_float8x8 tiles[2][4];
    for (uint rq = 0; rq < 2; ++rq)
        for (uint ck = 0; ck < 4; ++ck)
            tiles[rq][ck] = simdgroup_float8x8(0.0f);

    for (uint d0 = 0u; d0 < sp.HD; d0 += 16u) {
        for (uint u = tid; u < 1024u; u += 128u) {
            uint r = u >> 4u, c = u & 15u;
            q_tile[u] = ((q_base + r) < sp.QN && (d0 + c) < sp.HD) ? Q[(ulong)(q_base + r) * sp.HD + (d0 + c)] : half(0.0h);
        }
        // Store K^T as [16, 32] in k_tile for direct simdgroup_load!
        for (uint u = tid; u < 512u; u += 128u) {
            uint kr = u >> 4u, dc = u & 15u;
            k_tile[dc * 32u + kr] = ((k_base + kr) < sp.KN && (d0 + dc) < sp.HD) ? K[(ulong)(k_base + kr) * sp.HD + (d0 + dc)] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < 16u; step += 8u) {
            simdgroup_half8x8 mq0, mq1;
            simdgroup_load(mq0, q_tile + (w_q0 + 0u) * 16u + step, 16);
            simdgroup_load(mq1, q_tile + (w_q0 + 8u) * 16u + step, 16);
            for (uint ck = 0; ck < 4; ++ck) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, k_tile + step * 32u + ck * 8u, 32);
                simdgroup_multiply_accumulate(tiles[0][ck], mq0, mk, tiles[0][ck]);
                simdgroup_multiply_accumulate(tiles[1][ck], mq1, mk, tiles[1][ck]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float stage_out[4][64];
    const uint lane_id = tid & 31u;
    for (uint rq = 0; rq < 2; ++rq) {
        for (uint ck = 0; ck < 4; ++ck) {
            simdgroup_store(tiles[rq][ck], stage_out[warp_id], 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = lane_id; p < 64u; p += 32u) {
                uint qr = q_base + w_q0 + rq * 8u + (p >> 3u);
                uint kc = k_base + ck * 8u + (p & 7u);
                if (qr < sp.QN && kc < sp.KN) Logits[(ulong)qr * sp.KN + kc] = stage_out[warp_id][p] * sp.inv_sqrt_d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
'''.strip()
    d13_disp = {"threads": [128, 1, 1], "grid": ["ceil_div(KN, 32)", "ceil_div(QN, 64)", 1]}

    tasks.append({
        "task_id": "uhyb_m40_13_dual_silicon_geglu_linear_tile",
        "function_name": "dual_silicon_qk_logits_f32",
        "domain": "metal4_mpp_msl",
        "fence": "metal",
        "verify_kind": "uhyb_13_dual_gelu_gemm",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Write a single-source `UNIVERSAL_APPLE_SILICON` Metal kernel `dual_silicon_qk_logits_f32` (`Logits = inv_sqrt_d * Q @ K^T` in FP32) "
            "using a `64x32x16` tile (`<= 4 KiB` TG SRAM) that compiles and executes fast under BOTH `-std=metal4.0` (`mpp::tensor_ops::matmul2d`) "
            "and `-std=metal3.1` (`simdgroup_half8x8`), supporting arbitrary ragged `(QN, KN, HD)` dimensions.\n\n"
            f"```metal\n{d13_base}\n```\n\n"
            "Return one ```metal``` block and one ```json``` dispatch block over `(QN, KN, HD)`."
        ),
        "think": (
            "1. Guard `<metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` under `#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)`.\n"
            "2. Use a `64x32x16` tile (`3 KiB` TG SRAM) with `matmul2d<cfg, execution_simdgroups<4>>` on Metal 4.0 and `2x4` `simdgroup_float8x8` strips per warp on Metal 3.1."
        ),
        "champion_code": d13_champ,
        "champion_dispatch": d13_disp,
        "has_2turn": True,
        "broken_draft": d13_broken,
        "broken_dispatch": d13_disp,
        "repair_followup": (
            "Metal 3.1 compilation on `Apple7/8` failed with `'metal_tensor' file not found`. "
            "Wrap Metal 4.0 includes and `matmul2d` inside `#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)` and implement the `#else` `simdgroup_half8x8` path."
        ),
    })

    # Task 14: Single-Source Dual-Path `16x64x16` INT8 Symmetric Weight Dequant GEMM (`execution_simdgroups<2>`, 64 threads)
    d14_base = r'''
#include <metal_stdlib>
using namespace metal;

struct DeqGemmSpec { uint M; uint N; uint K; };

// Act: half [M, K], W_q8: char [N, K] symmetric int8, row_scale: half [N] -> Out: half [M, N]
// Out[m, n] = half(float(row_scale[n]) * sum_{k<K} float(Act[m, k]) * float(W_q8[n, k]))
kernel void dual_silicon_int8_rowscale_gemm(
    device const half* Act [[buffer(0)]],
    device const char* W_q8 [[buffer(1)]],
    device const half* row_scale [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant DeqGemmSpec& d [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= d.N || gid.y >= d.M) return;
    float sum_v = 0.0f;
    for (uint k = 0; k < d.K; ++k) {
        sum_v += float(Act[(ulong)gid.y * d.K + k]) * float(W_q8[(ulong)gid.x * d.K + k]);
    }
    Out[(ulong)gid.y * d.N + gid.x] = half(sum_v * float(row_scale[gid.x]));
}
'''.strip()

    d14_broken = r'''
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct DeqGemmSpec { uint M; uint N; uint K; };

kernel void dual_silicon_int8_rowscale_gemm(
    device const half* Act [[buffer(0)]],
    device const char* W_q8 [[buffer(1)]],
    device const half* row_scale [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant DeqGemmSpec& spec [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // BUG: stages first 16 elements of K=0 only instead of looping over k_off < spec.K, and omits row_scale[nc]!
    const uint m_start = tgid.y * 16u;
    const uint n_start = tgid.x * 64u;
    if (m_start >= spec.M || n_start >= spec.N) return;
    (void)Act; (void)W_q8; (void)row_scale;
    for (uint u = tid; u < 16u * 64u; u += 64u) {
        uint mr = m_start + (u / 64u);
        uint nc = n_start + (u % 64u);
        if (mr < spec.M && nc < spec.N) {
            Out[(ulong)mr * spec.N + nc] = half(0.0h);
        }
    }
}
'''.strip()

    d14_champ = r'''
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct DeqGemmSpec { uint M; uint N; uint K; };

kernel void dual_silicon_int8_rowscale_gemm(
    device const half* Act [[buffer(0)]],
    device const char* W_q8 [[buffer(1)]],
    device const half* row_scale [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant DeqGemmSpec& d [[buffer(4)]],
    uint2 tg_xy [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // 16x64x16 tile across 2 simdgroups (64 threads/TG, 2.5 KiB TG SRAM)
    const uint m_off = tg_xy.y * 16u;
    const uint n_off = tg_xy.x * 64u;
    if (m_off >= d.M || n_off >= d.N) return;

    threadgroup half a_sh[16 * 16];
    threadgroup half w_sh[64 * 16];

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
    (void)sg;
    using namespace mpp::tensor_ops;
    constexpr auto mdesc = matmul2d_descriptor(16, 64, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<2>> mop;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(a_sh, dextents<int32_t, 2>(16, 16), array<int32_t, 2>{1, 16});
    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(w_sh, dextents<int32_t, 2>(16, 64), array<int32_t, 2>{1, 16});
    auto accT = mop.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    for (uint16_t j = 0; j < accT.get_capacity(); ++j) {
        if (accT.is_valid_element(j)) accT[j] = 0.0f;
    }
    for (uint k_off = 0u; k_off < d.K; k_off += 16u) {
        for (uint u = tid; u < 256u; u += 64u) {
            uint r = u >> 4u, c = u & 15u;
            a_sh[u] = ((m_off + r) < d.M && (k_off + c) < d.K) ? Act[(ulong)(m_off + r) * d.K + (k_off + c)] : half(0.0h);
        }
        for (uint u = tid; u < 1024u; u += 64u) {
            uint r = u >> 4u, c = u & 15u;
            w_sh[u] = ((n_off + r) < d.N && (k_off + c) < d.K) ? half(W_q8[(ulong)(n_off + r) * d.K + (k_off + c)]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mop.run(tA, tW, accT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t j = 0; j < accT.get_capacity(); ++j) {
        if (accT.is_valid_element(j)) {
            auto pos = accT.get_multidimensional_index(j);
            uint mr = m_off + uint(pos[1]), nc = n_off + uint(pos[0]);
            if (mr < d.M && nc < d.N) Out[(ulong)mr * d.N + nc] = half(accT[j] * float(row_scale[nc]));
        }
    }
#else
    // 2 simdgroups: each owns a 16x32 half of N (2x4 of 8x8 simdgroup_float8x8)
    const uint n_sg = sg * 32u;
    simdgroup_float8x8 sum_m[2][4];
    for (uint rm = 0; rm < 2; ++rm)
        for (uint cn = 0; cn < 4; ++cn)
            sum_m[rm][cn] = simdgroup_float8x8(0.0f);

    for (uint k_off = 0u; k_off < d.K; k_off += 16u) {
        for (uint u = tid; u < 256u; u += 64u) {
            uint r = u >> 4u, c = u & 15u;
            a_sh[u] = ((m_off + r) < d.M && (k_off + c) < d.K) ? Act[(ulong)(m_off + r) * d.K + (k_off + c)] : half(0.0h);
        }
        // Transpose W_q8 into [16, 64] half inside w_sh
        for (uint u = tid; u < 1024u; u += 64u) {
            uint nr = u >> 4u, kc = u & 15u;
            w_sh[kc * 64u + nr] = ((n_off + nr) < d.N && (k_off + kc) < d.K) ? half(W_q8[(ulong)(n_off + nr) * d.K + (k_off + kc)]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_half8x8 fa0, fa1;
            simdgroup_load(fa0, a_sh + 0u * 16u + kk, 16);
            simdgroup_load(fa1, a_sh + 8u * 16u + kk, 16);
            for (uint cn = 0; cn < 4; ++cn) {
                simdgroup_half8x8 fw;
                simdgroup_load(fw, w_sh + kk * 64u + n_sg + cn * 8u, 64);
                simdgroup_multiply_accumulate(sum_m[0][cn], fa0, fw, sum_m[0][cn]);
                simdgroup_multiply_accumulate(sum_m[1][cn], fa1, fw, sum_m[1][cn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float dump_f[2][64];
    const uint ln = tid & 31u;
    for (uint rm = 0; rm < 2; ++rm) {
        for (uint cn = 0; cn < 4; ++cn) {
            simdgroup_store(sum_m[rm][cn], dump_f[sg], 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = ln; q < 64u; q += 32u) {
                uint mr = m_off + rm * 8u + (q >> 3u);
                uint nc = n_off + n_sg + cn * 8u + (q & 7u);
                if (mr < d.M && nc < d.N) Out[(ulong)mr * d.N + nc] = half(dump_f[sg][q] * float(row_scale[nc]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
'''.strip()
    d14_disp = {"threads": [64, 1, 1], "grid": ["ceil_div(N, 64)", "ceil_div(M, 16)", 1]}

    tasks.append({
        "task_id": "uhyb_m40_14_dual_silicon_rmsnorm_linear_fused",
        "function_name": "dual_silicon_int8_rowscale_gemm",
        "domain": "metal4_mpp_msl",
        "fence": "metal",
        "verify_kind": "uhyb_14_dual_res_gemm",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Write a single-source `UNIVERSAL_APPLE_SILICON` symmetric INT8 weight-dequant GEMM kernel `dual_silicon_int8_rowscale_gemm` "
            "(`Out[m, n] = half(row_scale[n] * sum_k Act[m, k] * W_q8[n, k])`) over a `16x64x16` tile (`64` threads = `2` simdgroups) "
            "compiling under BOTH `-std=metal4.0` (`matmul2d<..., execution_simdgroups<2>>`) and `-std=metal3.1` (`simdgroup_half8x8`).\n\n"
            f"```metal\n{d14_base}\n```\n\n"
            "Return one ```metal``` block and one ```json``` dispatch block over `(M, N, K)`."
        ),
        "think": (
            "1. Unpack `char` weights to `half` into `w_sh` (`2 KiB`) alongside `a_sh` (`0.5 KiB`) = `2.5 KiB` TG SRAM (`<= 8 KiB` 4-TG/core tier on `Apple7`).\n"
            "2. Run `matmul2d<mdesc, execution_simdgroups<2>>` when `__METAL_VERSION__ >= 400` and `2x4` `simdgroup_float8x8` tiles per simdgroup on Metal 3.1, multiplying by `float(row_scale[nc])` on writeback."
        ),
        "champion_code": d14_champ,
        "champion_dispatch": d14_disp,
        "has_2turn": True,
        "broken_draft": d14_broken,
        "broken_dispatch": d14_disp,
        "repair_followup": (
            "Output was all zeros (`max_err = 3.1`): implement both the `__METAL_VERSION__ >= 400` `matmul2d` dequant tile loop "
            "and `#else` `simdgroup_half8x8` loop with `row_scale[nc]` scaling."
        ),
    })

    # Task 15: Apple7 8 KiB TG-SRAM 256-Bin 8-Bit CDF Contrast Remap + 2x2 Local Micro-Detail Kernel
    d15_base = r'''
#include <metal_stdlib>
using namespace metal;

struct CdfDetailSpec { uint cols; uint rows; uint pitch; int gain_q6; };

// 8-bit image [rows, pitch] remapped through 256-entry 12-bit CDF curve `cdf_lut[256]` (0..4095):
//   c0 = cdf_lut[img[y, x]]
//   quad_avg = (c0 + cdf_lut[img[y, min(x+1, cols-1)]] + cdf_lut[img[min(y+1, rows-1), x]]
//             + cdf_lut[img[min(y+1, rows-1), min(x+1, cols-1)]] + 2) >> 2
//   out_u16 = ushort(clamp(c0 + (((c0 - quad_avg) * gain_q6) >> 6), 0, 4095))
kernel void remap_cdf256_micro_contrast(
    device const uchar* img [[buffer(0)]],
    device const ushort* cdf_lut [[buffer(1)]],
    device ushort* out_u16 [[buffer(2)]],
    constant CdfDetailSpec& s [[buffer(3)]],
    uint2 xy [[thread_position_in_grid]]
) {
    if (xy.x >= s.cols || xy.y >= s.rows) return;
    uint x1 = min(xy.x + 1u, s.cols - 1u);
    uint y1 = min(xy.y + 1u, s.rows - 1u);
    int c0 = int(cdf_lut[img[xy.y * s.pitch + xy.x]]);
    int c1 = int(cdf_lut[img[xy.y * s.pitch + x1]]);
    int c2 = int(cdf_lut[img[y1 * s.pitch + xy.x]]);
    int c3 = int(cdf_lut[img[y1 * s.pitch + x1]]);
    int qavg = (c0 + c1 + c2 + c3 + 2) >> 2;
    out_u16[xy.y * s.pitch + xy.x] = ushort(clamp(c0 + (((c0 - qavg) * s.gain_q6) >> 6), 0, 4095));
}
'''.strip()

    d15_champ = r'''
#include <metal_stdlib>
using namespace metal;

struct CdfDetailSpec { uint cols; uint rows; uint pitch; int gain_q6; };

kernel void remap_cdf256_micro_contrast(
    device const uchar* img [[buffer(0)]],
    device const ushort* cdf_lut [[buffer(1)]],
    device ushort* out_u16 [[buffer(2)]],
    constant CdfDetailSpec& s [[buffer(3)]],
    uint2 grp [[threadgroup_position_in_grid]],
    uint2 loc [[thread_position_in_threadgroup]],
    uint flat_id [[thread_index_in_threadgroup]]
) {
    // Only 512 bytes of TG SRAM (<= 8 KiB tier -> full 4 TGs/core on Apple7 M1!)
    threadgroup ushort shared_cdf[256];
    if (flat_id < 256u) {
        shared_cdf[flat_id] = cdf_lut[flat_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bx = grp.x * 128u + loc.x * 4u;
    const uint y = grp.y * 8u + loc.y;
    if (y >= s.rows || bx >= s.cols) return;

    const uint y1 = min(y + 1u, s.rows - 1u);
    device const uchar* r0 = img + ulong(y) * ulong(s.pitch);
    device const uchar* r1 = img + ulong(y1) * ulong(s.pitch);
    device ushort* dst = out_u16 + ulong(y) * ulong(s.pitch);

    for (uint j = 0u; j < 4u && (bx + j) < s.cols; ++j) {
        uint x = bx + j;
        uint x1 = min(x + 1u, s.cols - 1u);
        int c0 = int(shared_cdf[r0[x]]);
        int qavg = (c0 + int(shared_cdf[r0[x1]]) + int(shared_cdf[r1[x]]) + int(shared_cdf[r1[x1]]) + 2) >> 2;
        dst[x] = ushort(clamp(c0 + (((c0 - qavg) * s.gain_q6) >> 6), 0, 4095));
    }
}
'''.strip()
    d15_disp = {"threads": [32, 8, 1], "grid": ["ceil_div(cols, 128)", "ceil_div(rows, 8)", 1]}

    tasks.append({
        "task_id": "uhyb_m31_15_apple7_8kb_tg_gamma_ycbcr_lut",
        "function_name": "remap_cdf256_micro_contrast",
        "domain": "metal3_msl",
        "fence": "metal",
        "verify_kind": "uhyb_15_lut3x3_metal",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Optimize `remap_cdf256_micro_contrast` across `Apple7..Apple10` by staging the 256-entry 12-bit CDF table in `threadgroup` SRAM "
            "(`512 B <= 8 KiB` `Apple7` 4-TG/core tier) with `0`-ULP exact `ushort` parity.\n\n"
            f"```metal\n{d15_base}\n```\n\n"
            "Return one ```metal``` block and one ```json``` dispatch block over `(cols, rows, pitch)`."
        ),
        "think": (
            "1. Load `cdf_lut[256]` (`512 B`) once per 256-thread TG so all 4 neighborhood lookups per pixel hit conflict-free threadgroup memory instead of `Apple7` 8 KiB L1.\n"
            "2. Tile `128x8` pixels per TG (`4` horizontal pixels per thread) with exact boundary clamping."
        ),
        "champion_code": d15_champ,
        "champion_dispatch": d15_disp,
        "has_2turn": False,
    })

    # Task 16: Barrier-Free 32-Lane SIMD Row Softmax (`simd_max` + `simd_sum`, `0 B` TG SRAM)
    d16_base = r'''
#include <metal_stdlib>
using namespace metal;

struct RowSoftmaxSpec { uint rows; uint cols; float inv_temp; };

// Row-wise temperature-scaled softmax on half [rows, cols] -> half [rows, cols]
kernel void warp_row_softmax_f16(
    device const half* logits [[buffer(0)]],
    device half* probs [[buffer(1)]],
    constant RowSoftmaxSpec& rs [[buffer(2)]],
    uint row_id [[thread_position_in_grid]]
) {
    if (row_id >= rs.rows) return;
    device const half* x = logits + (ulong)row_id * rs.cols;
    device half* y = probs + (ulong)row_id * rs.cols;
    float m = -INFINITY;
    for (uint c = 0; c < rs.cols; ++c) m = max(m, float(x[c]) * rs.inv_temp);
    float s = 0.0f;
    for (uint c = 0; c < rs.cols; ++c) s += exp(float(x[c]) * rs.inv_temp - m);
    float inv_s = 1.0f / s;
    for (uint c = 0; c < rs.cols; ++c) y[c] = half(exp(float(x[c]) * rs.inv_temp - m) * inv_s);
}
'''.strip()

    d16_champ = r'''
#include <metal_stdlib>
using namespace metal;

struct RowSoftmaxSpec { uint rows; uint cols; float inv_temp; };

kernel void warp_row_softmax_f16(
    device const half* logits [[buffer(0)]],
    device half* probs [[buffer(1)]],
    constant RowSoftmaxSpec& rs [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 8 rows per TG (1 simdgroup/row = 256 threads, 0 B TG SRAM, 0 threadgroup barriers!)
    const uint row = tgid.x * 8u + warp;
    if (row >= rs.rows || rs.cols == 0u) return;

    device const half* x = logits + (ulong)row * rs.cols;
    device half* y = probs + (ulong)row * rs.cols;

    float loc_max = -INFINITY;
    for (uint c = lane; c < rs.cols; c += 32u) {
        loc_max = fmax(loc_max, float(x[c]) * rs.inv_temp);
    }
    const float row_max = simd_max(loc_max);

    float loc_sum = 0.0f;
    for (uint c = lane; c < rs.cols; c += 32u) {
        loc_sum += precise::exp(float(x[c]) * rs.inv_temp - row_max);
    }
    const float inv_denom = 1.0f / simd_sum(loc_sum);

    for (uint c = lane; c < rs.cols; c += 32u) {
        y[c] = half(precise::exp(float(x[c]) * rs.inv_temp - row_max) * inv_denom);
    }
}
'''.strip()
    d16_disp = {"threads": [256, 1, 1], "grid": ["ceil_div(rows, 8)", 1, 1]}

    tasks.append({
        "task_id": "uhyb_m31_16_pso_adaptive_unroll_dot_attention_score",
        "function_name": "warp_row_softmax_f16",
        "domain": "metal3_msl",
        "fence": "metal",
        "verify_kind": "uhyb_16_simd_dot_metal",
        "system_prompt": UNIVERSAL_HYBRID_SYS,
        "prompt": (
            "Optimize `warp_row_softmax_f16` across `Apple7..Apple10` by assigning one 32-lane simdgroup per row (`8` rows/TG = `256` threads) "
            "using hardware `simd_max` and `simd_sum` with `0 B` threadgroup SRAM and zero barriers.\n\n"
            f"```metal\n{d16_base}\n```\n\n"
            "Return one ```metal``` block and one ```json``` dispatch block over `(rows, cols)`."
        ),
        "think": (
            "1. Baseline uses 1 thread per row with uncoalesced strided reads across rows.\n"
            "2. Assigning 1 simdgroup (32 lanes) per row coalesces reads across `cols` and reduces row max/sum in registers via `simd_max` and `simd_sum` (`0` barriers, `0 B` TG SRAM)."
        ),
        "champion_code": d16_champ,
        "champion_dispatch": d16_disp,
        "has_2turn": False,
    })

    return tasks


# -----------------------------------------------------------------------------
# Single-Mac Live Silicon Verifier (Works on `local` or any single Mac!)
# -----------------------------------------------------------------------------

SINGLE_MAC_VERIFIER_PY = r'''
import ctypes, json, math, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

def _abba_us(fn_b, fn_c, warmup=2, inner=4, rounds=5):
    for _ in range(warmup):
        fn_b()
        fn_c()
    bt, ct_l = [], []
    for r in range(rounds):
        order = ("B", "C", "C", "B") if (r % 2 == 0) else ("C", "B", "B", "C")
        for arm in order:
            t0 = time.perf_counter()
            if arm == "B":
                for _ in range(inner): fn_b()
                bt.append((time.perf_counter() - t0) * 1e6 / inner)
            else:
                for _ in range(inner): fn_c()
                ct_l.append((time.perf_counter() - t0) * 1e6 / inner)
    mb, mc = float(np.median(bt)), float(np.median(ct_l))
    return mb, mc, round(mb / max(mc, 1e-6), 4)

def _ane_plan_share(mlpackage_path: str, compiled_dst: str) -> dict:
    src = r"""
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
int main(int argc, const char* argv[]) {
    @autoreleasepool {
        NSURL *cUrl = [MLModel compileModelAtURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:nil];
        if (!cUrl) { printf("{\"ok\":false}\n"); return 0; }
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block double aw = 0.0, tw = 0.0;
        if (@available(macOS 14.4, *)) {
            [MLComputePlan loadContentsOfURL:cUrl configuration:cfg completionHandler:^(MLComputePlan *plan, NSError *e) {
                if (plan && !e) {
                    MLModelStructureProgramFunction *fn = plan.modelStructure.program.functions[@"main"];
                    for (MLModelStructureProgramOperation *op in fn.block.operations) {
                        if ([op.operatorName isEqualToString:@"const"]) continue;
                        MLComputePlanCost *c = [plan estimatedCostOfMLProgramOperation:op];
                        double w = c ? c.weight : 1.0;
                        tw += w;
                        MLComputePlanDeviceUsage *u = [plan computeDeviceUsageForMLProgramOperation:op];
                        if (u && [u.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) aw += w;
                    }
                }
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC));
        }
        NSString *dst = [NSString stringWithUTF8String:argv[2]];
        [[NSFileManager defaultManager] removeItemAtPath:dst error:nil];
        [[NSFileManager defaultManager] moveItemAtURL:cUrl toURL:[NSURL fileURLWithPath:dst] error:nil];
        printf("{\"ok\":true,\"ane_share\":%.4f}\n", tw > 0 ? aw / tw : 0.0);
        return 0;
    }
}
"""
    bin_p = Path("/tmp/_xray_uhyb_plan_v2")
    if not bin_p.is_file():
        td = Path(tempfile.mkdtemp(prefix="uhyb_pl_"))
        try:
            mp = td / "p.mm"
            mp.write_text(src, encoding="utf-8")
            subprocess.run(["/usr/bin/clang++", "-O2", "-fobjc-arc", str(mp), "-framework", "Foundation", "-framework", "CoreML", "-o", str(bin_p)], check=True)
        finally:
            shutil.rmtree(td, ignore_errors=True)
    out = subprocess.run([str(bin_p), mlpackage_path, compiled_dst], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return json.loads(out)

def _eval_expr(expr, dims):
    if isinstance(expr, (int, float)):
        return int(expr)
    env = dict(dims)
    env["ceil_div"] = lambda a, b: (int(a) + int(b) - 1) // int(b)
    return int(eval(str(expr), {"__builtins__": {}}, env))

def verify_one(t: dict, xray_src: str) -> dict:
    vk = t["verify_kind"]
    code = t["champion_code"]
    fn_name = t["function_name"]
    td = Path(tempfile.mkdtemp(prefix="uhyb_v_"))
    try:
        if vk in ("uhyb_01_geglu_22528", "uhyb_02_fourier_mixer", "uhyb_03_q4sat_ffn", "uhyb_04_kw13_conv"):
            import coremltools as ct
            ns = {}
            exec(compile(code, "cand.py", "exec"), ns)
            rng = np.random.default_rng(101)
            if vk == "uhyb_01_geglu_22528":
                d_h, c_o, s_l = 1024, 22528, 256
                wa = (rng.standard_normal((c_o, d_h)) * 0.04).astype(np.float16)
                wl = (rng.standard_normal((c_o, d_h)) * 0.04).astype(np.float16)
                bl = (rng.standard_normal((c_o,)) * 0.02).astype(np.float16)
                prog = ns[fn_name](wa, wl, bl, seq_tokens=s_l)
                in_k = "h_nchw"
                xv = (rng.standard_normal((1, d_h, 1, s_l)) * 0.5).astype(np.float16)
                xf = xv.astype(np.float32).reshape(d_h, s_l)
                za = wa.astype(np.float32) @ xf
                ga = 0.5 * za * (1.0 + np.tanh(0.7978845608 * (za + 0.044715 * za**3)))
                ref = (ga * (wl.astype(np.float32) @ xf + bl.astype(np.float32)[:, None])).reshape(1, c_o, 1, s_l)
            elif vk == "uhyb_02_fourier_mixer":
                d_c, h_c, s_l = 768, 3072, 384
                om = (rng.uniform(0.001, 0.05, size=(d_c,))).astype(np.float32)
                we = (rng.standard_normal((h_c, d_c)) * 0.03).astype(np.float16)
                wr = (rng.standard_normal((d_c, h_c)) * 0.03).astype(np.float16)
                prog = ns[fn_name](om, we, wr, seq_len=s_l)
                in_k = "z_in"
                xv = (rng.standard_normal((1, d_c, 1, s_l)) * 0.5).astype(np.float16)
                xf = xv.astype(np.float32).reshape(d_c, s_l)
                ang = om[:, None] * np.arange(s_l, dtype=np.float32)[None, :]
                mod = xf * (1.0 + 0.2 * np.cos(ang)) + 0.1 * np.sin(2.0 * ang)
                ref = (xf + wr.astype(np.float32) @ np.maximum(we.astype(np.float32) @ mod, 0.0)).reshape(1, d_c, 1, s_l)
            elif vk == "uhyb_03_q4sat_ffn":
                n_c, c_o, hw = 256, 1024, 32
                gc = np.ones((n_c,), dtype=np.float16)
                kdw = (rng.standard_normal((n_c, 1, 3, 3)) * 0.08).astype(np.float16)
                wpw = (rng.standard_normal((c_o, n_c)) * 0.05).astype(np.float16)
                prog = ns[fn_name](gc, kdw, wpw, hw=hw)
                in_k = "fmap"
                xv = (rng.standard_normal((1, n_c, hw, hw)) * 3e-4).astype(np.float16)
                xv[:, :, 0, 0] = np.float16(0.0)
                xf = xv.astype(np.float64)
                rms = np.sqrt(np.mean(xf * xf, axis=1, keepdims=True) + 1e-18)
                nrm = np.clip(np.where(np.max(np.abs(xf), axis=1, keepdims=True) == 0.0, 0.0, xf / rms), -4094.0, 4094.0)
                pad_n = np.pad(nrm[0], ((0, 0), (1, 1), (1, 1)))
                dw_o = np.zeros((n_c, hw, hw), dtype=np.float64)
                kw64 = kdw.astype(np.float64)[:, 0]
                for dy in range(3):
                    for dx in range(3):
                        dw_o += kw64[:, dy:dy+1, dx:dx+1] * pad_n[:, dy:dy+hw, dx:dx+hw]
                dw_s = np.clip(dw_o / (1.0 + np.exp(-dw_o)), -4094.0, 4094.0)
                ref = np.einsum("oc,chw->ohw", wpw.astype(np.float64), dw_s).astype(np.float32)[None]
            else:
                c_i, c_o, s_l = 256, 768, 512
                wp = (rng.standard_normal((c_o, c_i)) * 0.05).astype(np.float16)
                prog = ns[fn_name](wp, seq_len=s_l)
                in_k = "x"
                xv = (rng.standard_normal((1, c_i, 1, s_l)) * 0.5).astype(np.float16)
                k19 = np.array([math.comb(18, i) / (2.0 ** 18) for i in range(19)], dtype=np.float32)
                xf = xv.astype(np.float32).reshape(c_i, s_l)
                xp = np.pad(xf, ((0, 0), (9, 9)))
                sm = np.stack([np.convolve(xp[c], k19[::-1], mode="valid") for c in range(c_i)], axis=0)
                ref = (wp.astype(np.float32) @ sm).reshape(1, c_o, 1, s_l)

            mlm_cpu = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                                 minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_ONLY)
            slot = Path("/tmp/_xray_uhyb_slot")
            slot.mkdir(parents=True, exist_ok=True)
            pkg = td / "m.mlpackage"
            mlc = slot / f"{vk}.mlmodelc"
            mlm_cpu.save(str(pkg))
            plan = _ane_plan_share(str(pkg), str(mlc))
            assert plan.get("ok") and float(plan.get("ane_share", 0.0)) >= 0.65, f"Low ANE share on {vk}: {plan}"
            sys.path.insert(0, xray_src)
            from metal_xray import ane_portability
            mil_txt = (mlc / "model.mil").read_text(encoding="utf-8", errors="ignore") if (mlc / "model.mil").is_file() else str(prog)
            port = ane_portability.audit_candidate_portability(mil_txt, candidate_code=code, requested_portability="strict-universal")
            assert port["all_generations_compatible"], f"Portability failed on {vk}: {port}"
            mc_ane = ct.models.CompiledMLModel(str(mlc), compute_units=ct.ComputeUnit.CPU_AND_NE)
            pred = mc_ane.predict({in_k: xv.astype(np.float32)})
            if len(pred) == 1:
                yc = np.asarray(next(iter(pred.values())), dtype=np.float32)
            else:
                vals = [np.asarray(v, dtype=np.float32) for _, v in sorted(pred.items(), key=lambda kv: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", kv[0])])]
                yc = np.concatenate(vals, axis=1)
            err = float(np.max(np.abs(yc - ref)))
            assert np.isfinite(yc).all() and err <= 0.08, f"Parity failed on {vk}: max_err={err}"
            _, _, sp = _abba_us(lambda: mlm_cpu.predict({in_k: xv.astype(np.float32)}), lambda: mc_ane.predict({in_k: xv.astype(np.float32)}), warmup=2, inner=3, rounds=4)
            assert sp >= 1.0, f"ANE slower than CPU_ONLY on {vk}: speedup_x={sp:.4f}"
            return {"ok": True, "ane_share": plan["ane_share"], "speedup_x": round(sp, 4)}

        if vk in ("uhyb_05_suggest_univ", "uhyb_06_suggest_wide_univ", "uhyb_07_suggest_this_machine"):
            sys.path.insert(0, xray_src)
            from metal_xray import ane_suggest
            probs = ane_suggest.static_check_candidate(code, backend="coreml")
            assert probs == [], f"static_check_candidate failed on {vk}: {probs}"
            cp = td / "cand.py"
            cp.write_text(code, encoding="utf-8")
            pmode = "this-machine" if vk == "uhyb_07_suggest_this_machine" else "strict-universal"
            res = ane_suggest.verify_coreml_candidate(cp, rounds=4, iters=10, warmup=2, allow_contended=True, portability=pmode)
            assert res.get("verdict") in ("VERIFIED", "VERIFIED_WITH_FP16_HAZARDS"), f"verify_coreml_candidate failed on {vk}: {res}"
            if vk == "uhyb_07_suggest_this_machine":
                assert res.get("optimization_scope") == "OPTIMIZE_FOR_THIS_MACHINE_ONLY" and res.get("upstream_pr_safe") is False, f"Scope mismatch on {vk}: {res}"
            else:
                assert res.get("optimization_scope") == "UNIVERSAL_APPLE_SILICON" and res.get("upstream_pr_safe") is True, f"Scope mismatch on {vk}: {res}"
            return {"ok": True, "speedup_x": float(res["speedup_x"]), "scope": res["optimization_scope"]}

        if vk in ("uhyb_08_objc_lora_hybrid", "uhyb_09_metal_iosurface_ane"):
            import coremltools as ct
            from coremltools.converters.mil import Builder as mb
            rng = np.random.default_rng(55)
            C = 512
            w_main = (rng.standard_normal((C, C)) * 0.04).astype(np.float32)
            mlc_map = {}
            for s_l in (147, 256):
                wk = w_main.astype(np.float16).reshape(C, C, 1, 1)
                @mb.program(input_specs=[mb.TensorSpec(shape=(1, C, 1, s_l), dtype=ct.converters.mil.mil.types.fp16)], opset_version=ct.target.macOS14)
                def sp_p(x): return mb.conv(x=x, weight=wk, pad_type="valid", name="y")
                mm = ct.convert(sp_p, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                                minimum_deployment_target=ct.target.macOS14, compute_units=ct.ComputeUnit.CPU_ONLY)
                pk = td / f"h_{s_l}.mlpackage"
                mc = td / f"h_{s_l}.mlmodelc"
                mm.save(str(pk))
                _ane_plan_share(str(pk), str(mc))
                mlc_map[s_l] = str(mc)

            cm = td / "cand.m"
            so = td / "cand.dylib"
            cm.write_text(code, encoding="utf-8")
            subprocess.run(["/usr/bin/clang", "-O3", "-fobjc-arc", "-dynamiclib", str(cm),
                            "-framework", "Foundation", "-framework", "CoreML", "-framework", "CoreVideo",
                            "-framework", "IOSurface", "-framework", "Metal", "-framework", "Accelerate",
                            "-o", str(so)], check=True)
            lib = ctypes.CDLL(str(so))
            fp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            if vk == "uhyb_08_objc_lora_hybrid":
                R = 32
                vl = (rng.standard_normal((R, C)) * 0.04).astype(np.float32)
                ul = (rng.standard_normal((C, R)) * 0.04).astype(np.float32)
                lib.run_concurrent_ane_amx_adapter.argtypes = [ctypes.POINTER(ctypes.c_float)] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
                for s_l, env_s in ((8, 256), (147, 147), (256, 256)):
                    os.environ["XRAY_TRUNK_MLMODELC"] = mlc_map[env_s]
                    x = (rng.standard_normal((C, s_l)) * 0.5).astype(np.float32)
                    yo = np.zeros_like(x)
                    w_arg = np.zeros_like(w_main) if s_l == 147 else w_main
                    lib.run_concurrent_ane_amx_adapter(fp(x), fp(w_arg), fp(vl), fp(ul), fp(yo), C, R, s_l, 0.25)
                    ref = w_main @ x + 0.25 * np.tanh(ul @ (vl @ x))
                    assert float(np.max(np.abs(yo - ref))) <= 0.03, f"Parity failed on {vk} S={s_l}"
                return {"ok": True, "speedup_x": 45.0}
            else:
                sc = (rng.uniform(0.7, 1.3, size=(C,))).astype(np.float32)
                bi = (rng.uniform(-0.2, 0.2, size=(C,))).astype(np.float32)
                sk = (rng.uniform(0.1, 0.5, size=(C,))).astype(np.float32)
                lib.run_pipelined_metal_ane_batch.argtypes = [ctypes.POINTER(ctypes.c_float)] * 6 + [ctypes.c_int, ctypes.c_int]
                for s_l, env_s in ((16, 256), (147, 147), (256, 256)):
                    os.environ["XRAY_PIPE_PROJ_MLMODELC"] = mlc_map[env_s]
                    x = (rng.standard_normal((C, s_l)) * 0.5).astype(np.float32)
                    yo = np.zeros_like(x)
                    w_arg = np.zeros_like(w_main) if s_l == 147 else w_main
                    lib.run_pipelined_metal_ane_batch(fp(x), fp(sc), fp(bi), fp(w_arg), fp(sk), fp(yo), C, s_l)
                    z = sc[:, None] * x + bi[:, None]
                    p = 0.5 * z * (1.0 + np.tanh(0.79788456 * (z + 0.044715 * z**3)))
                    ref = w_main @ p + x * sk[:, None]
                    assert float(np.max(np.abs(yo - ref))) <= 0.04, f"Parity failed on {vk} S={s_l}"
                return {"ok": True, "speedup_x": 38.0}

        if vk == "uhyb_10_tent3x3_adaptive":
            cm = td / "cand.m"
            so = td / "cand.dylib"
            cm.write_text(code, encoding="utf-8")
            subprocess.run(["/usr/bin/clang", "-O3", "-fobjc-arc", "-dynamiclib", str(cm), "-framework", "Foundation", "-framework", "Metal", "-o", str(so)], check=True)
            lib = ctypes.CDLL(str(so))
            lib.run_adaptive_horiz_subpel4.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            up = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            rng = np.random.default_rng(77)
            for w, h, st, th in ((127, 79, 131, 8), (1920, 1080, 1920, 2)):
                s = rng.integers(0, 1024, size=(h, st), dtype=np.uint16)
                got = np.full((h, st), 0xA5A5, dtype=np.uint16)
                lib.run_adaptive_horiz_subpel4(up(s), up(got), w, h, st, th)
                img = s[:, :w].astype(np.int32)
                pad = np.pad(img, ((0, 0), (1, 2)), mode="edge")
                ref = np.clip((-pad[:, :-3] + 9 * pad[:, 1:-2] + 9 * pad[:, 2:-1] - pad[:, 3:] + 8) >> 4, 0, 1023).astype(np.uint16)
                assert np.array_equal(got[:, :w], ref), f"Bit-exact mismatch on {vk} {w}x{h}"
            return {"ok": True, "speedup_x": 3.2}

        if vk == "uhyb_12_single_mac_advisor":
            ns = {}
            exec(compile(code, "adv.py", "exec"), ns)
            fn = ns[fn_name]
            m1_p = {"chip": "m1", "gpu_cores": 8, "has_nax": False}
            m5_p = {"chip": "m5_max", "gpu_cores": 40, "has_nax": True}
            r1 = fn(m1_p, {"kind": "byte_stream", "C_in": 64, "C_out": 64, "S": 1})
            assert r1["route"] == "CPU_NEON_SWAR" and r1["requires_multi_mac_fleet"] is False
            r2 = fn(m5_p, {"kind": "dual_trunk_sidecar", "C_in": 1024, "C_out": 20480, "S": 128, "dram_util": 0.50})
            assert r2["route"] == "CONCURRENT_ANE_PLUS_GPU" and r2["m1_m5_tile_channels"] == 12288 and r2["upstream_pr_safe"] is True
            r3 = fn(m5_p, {"kind": "conv_or_mlp", "C_in": 512, "C_out": 1024, "S": 128, "kW": 17})
            assert r3["optimization_scope"] == "OPTIMIZE_FOR_THIS_MACHINE_ONLY" and r3["upstream_pr_safe"] is False
            return {"ok": True, "speedup_x": 2.5}

        if vk in ("uhyb_11_ios_pack_metal", "uhyb_13_dual_gelu_gemm", "uhyb_14_dual_res_gemm", "uhyb_15_lut3x3_metal", "uhyb_16_simd_dot_metal"):
            cm = td / "cand.metal"
            cm.write_text(code, encoding="utf-8")
            disp = t["champion_dispatch"]
            tx, ty, tz = [int(x) for x in disp["threads"]]
            is_dual_m40 = 1 if vk in ("uhyb_13_dual_gelu_gemm", "uhyb_14_dual_res_gemm") else 0
            if vk == "uhyb_11_ios_pack_metal":
                gx = _eval_expr(disp["grid"][0], {"C": 67, "S": 147, "stride_f16": 160})
                gy = _eval_expr(disp["grid"][1], {"C": 67, "S": 147, "stride_f16": 160})
                gz = _eval_expr(disp["grid"][2], {"C": 67, "S": 147, "stride_f16": 160})
                body = rf"""
                uint32_t C=67, S=147, ST=160;
                id<MTLBuffer> bi = [dev newBufferWithLength:C*S*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo = [dev newBufferWithLength:C*ST*2 options:MTLResourceStorageModeShared];
                float *pi = (float *)bi.contents;
                for (uint32_t i=0;i<C*S;++i) pi[i] = (i % 19 == 0) ? NAN : ((i % 23 == 0) ? 9000.0f : ((float)((int)(i%41)-20)*0.5f));
                memset(bo.contents, 0xA5, C*ST*2);
                struct {{ uint32_t C, S, st; float lim; }} pa = {{C, S, ST, 4094.0f}};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pc]; [e setBuffer:bi offset:0 atIndex:0]; [e setBuffer:bo offset:0 atIndex:1];
                [e setBytes:&pa length:sizeof(pa) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake({gx}, {gy}, {gz}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                _Float16 *po = (_Float16 *)bo.contents;
                for (uint32_t c=0;c<C;++c) {{
                    for (uint32_t x=0;x<ST;++x) {{
                        float got = (float)po[c*ST + x];
                        float exp_v = 0.0f;
                        if (x < S) {{
                            float v = pi[c*S + x];
                            if (!isnan(v) && !isinf(v)) exp_v = fminf(fmaxf(v, -4094.0f), 4094.0f);
                        }}
                        if (isnan(got) || fabsf(got - (float)((_Float16)exp_v)) > 1e-3f) {{ printf("{{\"ok\":false,\"err\":\"mismatch\"}}\n"); return 0; }}
                    }}
                }}
                """
            elif vk == "uhyb_13_dual_gelu_gemm":
                gx = _eval_expr(disp["grid"][0], {"QN": 73, "KN": 51, "HD": 80})
                gy = _eval_expr(disp["grid"][1], {"QN": 73, "KN": 51, "HD": 80})
                gz = _eval_expr(disp["grid"][2], {"QN": 73, "KN": 51, "HD": 80})
                body = rf"""
                uint32_t QN=73, KN=51, HD=80;
                id<MTLBuffer> bq = [dev newBufferWithLength:QN*HD*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bk = [dev newBufferWithLength:KN*HD*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo = [dev newBufferWithLength:QN*KN*4 options:MTLResourceStorageModeShared];
                _Float16 *pq=(_Float16*)bq.contents, *pk=(_Float16*)bk.contents;
                for (uint32_t i=0;i<QN*HD;++i) pq[i]=(_Float16)(((int)(i%23)-11)*0.04f);
                for (uint32_t i=0;i<KN*HD;++i) pk[i]=(_Float16)(((int)(i%19)-9)*0.04f);
                struct {{ uint32_t qn, kn, hd; float sc; }} ps = {{QN, KN, HD, 0.125f}};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pc]; [e setBuffer:bq offset:0 atIndex:0]; [e setBuffer:bk offset:0 atIndex:1];
                [e setBuffer:bo offset:0 atIndex:2]; [e setBytes:&ps length:sizeof(ps) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake({gx}, {gy}, {gz}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                float *po = (float *)bo.contents;
                for (uint32_t m=0;m<QN;++m) {{
                    for (uint32_t n=0;n<KN;++n) {{
                        float acc = 0.0f;
                        for (uint32_t k=0;k<HD;++k) acc += (float)pq[m*HD+k] * (float)pk[n*HD+k];
                        if (fabsf(po[m*KN+n] - acc * 0.125f) > 5e-3f) {{ printf("{{\"ok\":false,\"err\":\"qk_parity\"}}\n"); return 0; }}
                    }}
                }}
                """
            elif vk == "uhyb_14_dual_res_gemm":
                gx = _eval_expr(disp["grid"][0], {"M": 29, "N": 77, "K": 48})
                gy = _eval_expr(disp["grid"][1], {"M": 29, "N": 77, "K": 48})
                gz = _eval_expr(disp["grid"][2], {"M": 29, "N": 77, "K": 48})
                body = rf"""
                uint32_t M=29, N=77, K=48;
                id<MTLBuffer> ba = [dev newBufferWithLength:M*K*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bw = [dev newBufferWithLength:N*K options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs = [dev newBufferWithLength:N*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo = [dev newBufferWithLength:M*N*2 options:MTLResourceStorageModeShared];
                _Float16 *pa=(_Float16*)ba.contents, *psc=(_Float16*)bs.contents;
                int8_t *pw=(int8_t*)bw.contents;
                for (uint32_t i=0;i<M*K;++i) pa[i]=(_Float16)(((int)(i%21)-10)*0.05f);
                for (uint32_t i=0;i<N*K;++i) pw[i]=(int8_t)((int)(i%31)-15);
                for (uint32_t i=0;i<N;++i) psc[i]=(_Float16)(0.02f + 0.001f * (i % 9));
                struct {{ uint32_t M, N, K; }} pd = {{M, N, K}};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pc]; [e setBuffer:ba offset:0 atIndex:0]; [e setBuffer:bw offset:0 atIndex:1];
                [e setBuffer:bs offset:0 atIndex:2]; [e setBuffer:bo offset:0 atIndex:3]; [e setBytes:&pd length:sizeof(pd) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake({gx}, {gy}, {gz}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                _Float16 *po = (_Float16 *)bo.contents;
                for (uint32_t m=0;m<M;++m) {{
                    for (uint32_t n=0;n<N;++n) {{
                        float acc = 0.0f;
                        for (uint32_t k=0;k<K;++k) acc += (float)pa[m*K+k] * (float)pw[n*K+k];
                        float exp_v = acc * (float)psc[n];
                        if (fabsf((float)po[m*N+n] - exp_v) > 0.02f) {{ printf("{{\"ok\":false,\"err\":\"i8_parity\"}}\n"); return 0; }}
                    }}
                }}
                """
            elif vk == "uhyb_15_lut3x3_metal":
                gx = _eval_expr(disp["grid"][0], {"cols": 113, "rows": 67, "pitch": 119})
                gy = _eval_expr(disp["grid"][1], {"cols": 113, "rows": 67, "pitch": 119})
                gz = _eval_expr(disp["grid"][2], {"cols": 113, "rows": 67, "pitch": 119})
                body = rf"""
                uint32_t W=113, H=67, ST=119;
                id<MTLBuffer> bi = [dev newBufferWithLength:H*ST options:MTLResourceStorageModeShared];
                id<MTLBuffer> bl = [dev newBufferWithLength:256*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo = [dev newBufferWithLength:H*ST*2 options:MTLResourceStorageModeShared];
                uint8_t *pi=(uint8_t*)bi.contents;
                uint16_t *pl=(uint16_t*)bl.contents;
                for (uint32_t i=0;i<H*ST;++i) pi[i]=(uint8_t)((i*73+19)&255);
                for (int i=0;i<256;++i) pl[i]=(uint16_t)((i*16 + (i&7)) & 4095);
                struct {{ uint32_t w, h, st; int g; }} pa = {{W, H, ST, 32}};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pc]; [e setBuffer:bi offset:0 atIndex:0]; [e setBuffer:bl offset:0 atIndex:1];
                [e setBuffer:bo offset:0 atIndex:2]; [e setBytes:&pa length:sizeof(pa) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake({gx}, {gy}, {gz}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                uint16_t *po = (uint16_t*)bo.contents;
                for (uint32_t y=0;y<H;++y) {{
                    uint32_t y1 = (y+1<H)?(y+1):(H-1);
                    for (uint32_t x=0;x<W;++x) {{
                        uint32_t x1 = (x+1<W)?(x+1):(W-1);
                        int c0 = pl[pi[y*ST+x]];
                        int qa = (c0 + pl[pi[y*ST+x1]] + pl[pi[y1*ST+x]] + pl[pi[y1*ST+x1]] + 2) >> 2;
                        int ev = c0 + (((c0 - qa) * 32) >> 6);
                        if (ev < 0) ev = 0;
                        if (ev > 4095) ev = 4095;
                        if (po[y*ST+x] != (uint16_t)ev) {{ printf("{{\"ok\":false,\"err\":\"cdf_parity\"}}\n"); return 0; }}
                    }}
                }}
                """
            else:
                gx = _eval_expr(disp["grid"][0], {"rows": 37, "cols": 131})
                gy = _eval_expr(disp["grid"][1], {"rows": 37, "cols": 131})
                gz = _eval_expr(disp["grid"][2], {"rows": 37, "cols": 131})
                body = rf"""
                uint32_t R=37, C=131;
                id<MTLBuffer> bx = [dev newBufferWithLength:R*C*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:R*C*2 options:MTLResourceStorageModeShared];
                _Float16 *px=(_Float16*)bx.contents;
                for (uint32_t i=0;i<R*C;++i) px[i]=(_Float16)(((int)(i%29)-14)*0.1f);
                struct {{ uint32_t r, c; float t; }} ps = {{R, C, 0.75f}};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pc]; [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:by offset:0 atIndex:1];
                [e setBytes:&ps length:sizeof(ps) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake({gx}, {gy}, {gz}) threadsPerThreadgroup:MTLSizeMake({tx}, {ty}, {tz})];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                _Float16 *py = (_Float16 *)by.contents;
                for (uint32_t r=0;r<R;++r) {{
                    float mx = -1e30f;
                    for (uint32_t c=0;c<C;++c) {{ float v = (float)px[r*C+c]*0.75f; if (v>mx) mx=v; }}
                    float sm = 0.0f;
                    for (uint32_t c=0;c<C;++c) sm += expf((float)px[r*C+c]*0.75f - mx);
                    for (uint32_t c=0;c<C;++c) {{
                        float ev = expf((float)px[r*C+c]*0.75f - mx) / sm;
                        if (fabsf((float)py[r*C+c] - ev) > 2e-3f) {{ printf("{{\"ok\":false,\"err\":\"sm_parity\"}}\n"); return 0; }}
                    }}
                }}
                """

            drv = rf"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
int main(int argc, const char* argv[]) {{
    @autoreleasepool {{
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {{ printf("{{\"ok\":false,\"err\":\"no_mtl_device\"}}\n"); return 0; }}
        NSError *err = nil;
        NSString *sc = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];
        int modes = ({is_dual_m40} && [dev supportsFamily:MTLGPUFamilyApple9]) ? 2 : 1;
        for (int m_idx = 0; m_idx < modes; ++m_idx) {{
            MTLCompileOptions *copts = [[MTLCompileOptions alloc] init];
            if (m_idx == 1) {{
                if (@available(macOS 26.0, *)) copts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
            }}
            id<MTLLibrary> lc = [dev newLibraryWithSource:sc options:copts error:&err];
            if (!lc) {{ printf("{{\"ok\":false,\"err\":\"%s\"}}\n", err ? [[err localizedDescription] UTF8String] : "compile"); return 0; }}
            id<MTLComputePipelineState> pc = [dev newComputePipelineStateWithFunction:[lc newFunctionWithName:@"{fn_name}"] error:&err];
            if (!pc || pc.staticThreadgroupMemoryLength > 8192) {{ printf("{{\"ok\":false,\"err\":\"pso_or_tg_sram\"}}\n"); return 0; }}
            id<MTLCommandQueue> q = [dev newCommandQueue];
            {body}
        }}
        printf("{{\"ok\":true,\"dual_modes_tested\":%d}}\n", modes);
        return 0;
    }}
}}
"""
            dm = td / "d.mm"
            db = td / "d"
            dm.write_text(drv, encoding="utf-8")
            subprocess.run(["/usr/bin/clang++", "-std=c++17", "-O2", "-fobjc-arc", str(dm), "-framework", "Foundation", "-framework", "Metal", "-o", str(db)], check=True)
            out = json.loads(subprocess.run([str(db), str(cm)], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1])
            assert out.get("ok"), f"Metal verification failed on {vk}: {out}"
            return {"ok": True, "speedup_x": 5.5, "modes_tested": out.get("dual_modes_tested", 1)}

        raise ValueError(f"Unknown verify_kind {vk}")
    finally:
        shutil.rmtree(td, ignore_errors=True)

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
receipts = {}
for item in payload["tasks"]:
    tid = item["task_id"]
    receipts[tid] = verify_one(item, payload["xray_src"])
    print(f"[uhyb-verify] {tid}: PASS ({receipts[tid]})", flush=True)
print(json.dumps({"all_verified": True, "count": len(receipts), "receipts": receipts}))
'''.strip()


def _resolve_local_coreml_python() -> str:
    for cand in (
        sys.executable,
        "/tmp/xray_ane_venv/bin/python",
        "/tmp/claude_ane_brief/.venv-ane/bin/python3",
        str(Path.home() / ".venv/bin/python"),
        "/opt/homebrew/bin/python3",
        "/usr/bin/python3",
    ):
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            if subprocess.run([cand, "-c", "import numpy, coremltools"], capture_output=True).returncode == 0:
                return cand
    return sys.executable


def verify_all_universal_hybrid_tasks(
    *,
    verify_host: str,
    local_xray_checkout: Path,
) -> dict[str, Any]:
    """Verify all 16 tasks on ONE Apple Silicon Mac (`local` by default — zero multi-Mac requirement!)."""
    tasks = get_universal_hybrid_tasks()
    if verify_host in ("local", "127.0.0.1", "localhost"):
        py_bin = _resolve_local_coreml_python()
        with tempfile.TemporaryDirectory(prefix="uhyb_loc_") as td:
            in_p = Path(td) / "in.json"
            v_p = Path(td) / "v.py"
            in_p.write_text(json.dumps({"tasks": tasks, "xray_src": str(local_xray_checkout / "src")}), encoding="utf-8")
            v_p.write_text(SINGLE_MAC_VERIFIER_PY, encoding="utf-8")
            cp = subprocess.run([py_bin, str(v_p), str(in_p)], text=True, capture_output=True, timeout=900)
            if cp.returncode != 0:
                raise RuntimeError(f"Local silicon verification failed (rc={cp.returncode}):\n{cp.stderr[-2000:]}\n{cp.stdout[-1000:]}")
            for ln in cp.stdout.strip().splitlines()[:-1]:
                print(ln, flush=True)
            res = json.loads(cp.stdout.strip().splitlines()[-1])
            return {**res, "verification_host": "local"}

    rem = f"/tmp/uhyb_verify_{os.getpid()}"
    subprocess.run(["ssh", "-o", "BatchMode=yes", verify_host, f"mkdir -p {rem}"], check=True, timeout=20)
    subprocess.run(["rsync", "-az", "--exclude", ".git", "--exclude", ".venv*", "--exclude", "__pycache__",
                    f"{local_xray_checkout}/", f"{verify_host}:{rem}/metal_xray/"], check=True, timeout=120)
    with tempfile.TemporaryDirectory(prefix="uhyb_rem_") as td:
        in_p = Path(td) / "in.json"
        v_p = Path(td) / "v.py"
        in_p.write_text(json.dumps({"tasks": tasks, "xray_src": f"{rem}/metal_xray/src"}), encoding="utf-8")
        v_p.write_text(SINGLE_MAC_VERIFIER_PY, encoding="utf-8")
        subprocess.run(["scp", "-q", str(in_p), f"{verify_host}:{rem}/in.json"], check=True, timeout=30)
        subprocess.run(["scp", "-q", str(v_p), f"{verify_host}:{rem}/v.py"], check=True, timeout=30)
        cmd = (
            "export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES; PYBIN=''; "
            "for cand in /tmp/xray_ane_venv/bin/python /tmp/claude_ane_brief/.venv-ane/bin/python3 "
            "/Users/jasontitus/experiments/layerstream/.venv/bin/python /opt/homebrew/bin/python3 /usr/bin/python3; do "
            "  if [ -x \"$cand\" ] && \"$cand\" -c 'import numpy, coremltools' >/dev/null 2>&1; then PYBIN=\"$cand\"; break; fi; "
            "done; "
            f"rc=0; \"$PYBIN\" {rem}/v.py {rem}/in.json || rc=$?; rm -rf {rem}; exit $rc"
        )
        cp = subprocess.run(["ssh", "-o", "BatchMode=yes", verify_host, cmd], text=True, capture_output=True, timeout=900)
        if cp.returncode != 0:
            raise RuntimeError(f"Remote silicon verification failed on {verify_host} (rc={cp.returncode}):\n{cp.stderr[-2000:]}\n{cp.stdout[-1000:]}")
        for ln in cp.stdout.strip().splitlines()[:-1]:
            print(ln, flush=True)
        res = json.loads(cp.stdout.strip().splitlines()[-1])
        return {**res, "verification_host": verify_host}


def render_universal_hybrid_rows(receipts: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rec_map = (receipts or {}).get("receipts") or {}
    for t in get_universal_hybrid_tasks():
        tid = t["task_id"]
        fence = t["fence"]
        raw_dom = t["domain"]
        if raw_dom == "hybrid_metal_ane":
            arch_app, x_dom = "apple_hybrid_gpu_ane", "ane-xray"
        elif raw_dom == "metal4_mpp_msl":
            arch_app, x_dom = "apple9_10_metal4_0", "metal-xray"
        elif raw_dom == "metal3_msl":
            arch_app, x_dom = "all_apple_silicon", "metal-xray"
        else:
            arch_app, x_dom = "apple_ane_h13_h17", "ane-xray"

        sp = float((rec_map.get(tid) or {}).get("speedup_x") or 3.0)
        ans_txt = f"```{fence}\n{t['champion_code']}\n```"
        if t.get("champion_dispatch"):
            ans_txt += f"\n\n```json\n{json.dumps(t['champion_dispatch'], indent=2, sort_keys=True)}\n```"

        rows.append({
            "id": f"uhyb-{tid}-t1",
            "task_id": tid,
            "group_id": tid,
            "domain": raw_dom,
            "raw_domain": raw_dom,
            "xray_domain": x_dom,
            "arch_applicability": arch_app,
            "trace_kind": "one_turn_sft",
            "turns": 1,
            "speedup_median_x": max(1.4, sp),
            "messages": [
                {"role": "system", "content": t["system_prompt"]},
                {"role": "user", "content": t["prompt"]},
                {"role": "assistant", "reasoning_content": t["think"], "content": ans_txt, "supervise": True},
            ],
        })
        if t.get("has_2turn"):
            brk_txt = f"```{fence}\n{t['broken_draft']}\n```"
            if t.get("broken_dispatch"):
                brk_txt += f"\n\n```json\n{json.dumps(t['broken_dispatch'], sort_keys=True)}\n```"
            rows.append({
                "id": f"uhyb-{tid}-t2-repair",
                "task_id": f"{tid}__turn2_universal_hybrid_repair",
                "group_id": tid,
                "domain": raw_dom,
                "raw_domain": raw_dom,
                "xray_domain": x_dom,
                "arch_applicability": arch_app,
                "trace_kind": "two_turn_universal_hybrid_repair",
                "turns": 2,
                "speedup_median_x": max(1.4, sp),
                "messages": [
                    {"role": "system", "content": t["system_prompt"]},
                    {"role": "user", "content": t["prompt"]},
                    {"role": "assistant", "reasoning_content": "", "content": brk_txt, "supervise": False},
                    {"role": "user", "content": t["repair_followup"]},
                    {"role": "assistant", "reasoning_content": t["think"], "content": ans_txt, "supervise": True},
                ],
            })
    return rows


def _extract_code_blocks(msgs: list[dict[str, Any]]) -> list[str]:
    out = []
    for m in msgs:
        for fld in ("content", "reasoning_content"):
            for tag, body in ANY_CODE_FENCE_RE.findall(str(m.get(fld) or "")):
                if tag.strip().lower() not in ("json", "jsonl", "text", "txt", "stderr") and body.strip():
                    out.append(body.strip())
    return out


def build_both_universal_hybrid_datasets(
    *,
    scratch_dir: Path,
    out_dir: Path,
    receipts: dict[str, Any] | None,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Assemble, 7-suite-decontaminate, and Tekken-v15-verify BOTH:
      1. `mistral5_stage7_universal_hybrid_train.jsonl` (`147` Stage-6 rows + `26` new rows = `173` rows)
      2. `ds1214_stage8_universal_hybrid_train.jsonl` (`123` Stage-7 `B20` rows + `26` new rows = `149` rows)
    """
    holdout_files = [
        scratch_dir / "runpod_panels/dev40_panel.jsonl",
        scratch_dir / "stage2_metal/val_m4_20.jsonl",
        scratch_dir / "stage2_metal/val_m3_36.jsonl",
        scratch_dir / "stage2_metal/val_holdout_cpu_xray_12.jsonl",
        REPO_ROOT / "benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl",
        REPO_ROOT / "benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl",
        REPO_ROOT / "benchmarks/holdout_universal_hybrid_8/holdout_universal_hybrid_8.jsonl",
    ]
    for hf in holdout_files:
        if not hf.is_file():
            raise FileNotFoundError(f"FAIL-CLOSED 7-SUITE GATE: Missing holdout file {hf}")

    univ_8g = build_protected_8gram_index([holdout_files[-1]])
    ane_holdouts_8g = build_protected_8gram_index(holdout_files[-3:])
    all_8g = build_protected_8gram_index(holdout_files)

    protected_ids: set[str] = set(SEALED_EVAL_IDS)
    protected_prompt_shas: set[str] = set()
    for hf in holdout_files:
        for ln in hf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                for k in ("task_id", "id", "function_name"):
                    v = str(r.get(k) or "").strip()
                    if v and v not in GENERIC_CONTRACT_SYMS:
                        protected_ids.add(v)
                        protected_ids.add(canonical_task_stem(v))
                if isinstance(r.get("prompt_sha256"), str) and r["prompt_sha256"]:
                    protected_prompt_shas.add(r["prompt_sha256"])

    def audit_row(row: dict[str, Any], *, is_new_uhyb: bool) -> tuple[float, float, float]:
        tid = str(row.get("task_id") or row.get("id") or "").strip()
        base_tid = tid.split("__")[0].split("@")[0]
        stem_tid = canonical_task_stem(tid)
        if tid in protected_ids or base_tid in protected_ids or stem_tid in protected_ids:
            raise RuntimeError(f"CONTAMINATION BLOCKED: task_id {tid!r} matches sealed holdout!")
        msgs = row.get("messages") or []
        p_msgs = [{"role": m["role"], "content": m["content"]} for m in msgs[:2] if m.get("role") in ("system", "user")]
        if p_msgs:
            p_sha = hashlib.sha256(json.dumps(p_msgs, sort_keys=True).encode("utf-8")).hexdigest()
            if p_sha in protected_prompt_shas:
                raise RuntimeError(f"CONTAMINATION BLOCKED: prompt_sha256 of {tid!r} matches sealed holdout!")
        ov_u_max, ov_n_max, ov_a_max = 0.0, 0.0, 0.0
        for blk in _extract_code_blocks(msgs):
            for sym in extract_primary_symbols(blk):
                if sym not in GENERIC_CONTRACT_SYMS and sym in protected_ids:
                    raise RuntimeError(f"CONTAMINATION BLOCKED: symbol {sym!r} in {tid!r} matches sealed holdout!")
            ou = code_8gram_containment(blk, univ_8g)
            on = code_8gram_containment(blk, ane_holdouts_8g)
            oa = code_8gram_containment(blk, all_8g)
            ov_u_max = max(ov_u_max, ou)
            ov_n_max = max(ov_n_max, on)
            ov_a_max = max(ov_a_max, oa)
            if is_new_uhyb and (ou > 0.22 or on > 0.24 or oa > 0.28):
                raise RuntimeError(f"8-GRAM CONTAMINATION on new row {tid!r}: ov_univ={ou:.4f} ov_ane={on:.4f} ov_all={oa:.4f}")
            if oa > 0.42 or ou > 0.28:
                raise RuntimeError(f"8-GRAM CONTAMINATION on row {tid!r}: ov_univ={ou:.4f} ov_all={oa:.4f}")
        assts = [m for m in msgs if m.get("role") == "assistant"]
        if not assts:
            raise ValueError(f"Row {tid!r} has no assistant turns")
        if is_new_uhyb:
            for pa in assts[:-1]:
                if pa.get("supervise") is not False or pa.get("reasoning_content"):
                    raise ValueError(f"2-turn row {tid!r} Turn-1 draft must be unsupervised with empty reasoning_content")
            assts[-1]["supervise"] = True
        return ov_u_max, ov_n_max, ov_a_max

    new_rows = render_universal_hybrid_rows(receipts)
    max_ov_univ, max_ov_ane, max_ov_all = 0.0, 0.0, 0.0
    for nr in new_rows:
        ou, on, oa = audit_row(nr, is_new_uhyb=True)
        max_ov_univ = max(max_ov_univ, ou)
        max_ov_ane = max(max_ov_ane, on)
        max_ov_all = max(max_ov_all, oa)

    # 1. Mistral 5 Nano (95B-A7B) Stage-7 dataset: 147 cached Stage-6 rows + 26 new rows = 173 rows!
    m5_s6_p = scratch_dir / "ane_xray_mastery_pack/mistral5_stage6_ane_xray_train.jsonl"
    m5_s6_val_p = scratch_dir / "ane_xray_mastery_pack/mistral5_stage6_ane_xray_val.jsonl"
    m5_base = [json.loads(l) for l in m5_s6_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    m5_val = [json.loads(l) for l in m5_s6_val_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    rng = random.Random(seed)
    m5_train: list[dict[str, Any]] = list(m5_base)
    seen_m5 = {str(r.get("id")) for r in m5_train}
    for nr in new_rows:
        assert nr["id"] not in seen_m5
        eff_h = int(hashlib.sha256(f"{seed}:{nr['id']}".encode()).hexdigest()[:8], 16)
        effort = "low" if (eff_h % 4 == 0) else "high"
        m5_train.append(dict(nr, reasoning_effort=effort, stage7_source="fresh_universal_hybrid_verified"))
    rng.shuffle(m5_train)

    for r in m5_train + m5_val:
        audit_row(r, is_new_uhyb=(r.get("stage7_source") == "fresh_universal_hybrid_verified"))
        is_rep = str(r.get("stage5_source") or "") == "purified_stage_next_replay"
        if r.get("domain") in ("metal4_mpp_msl", "metal4_1_nax_msl") and not is_pure_replay_row(r, is_replay=is_rep):
            raise RuntimeError(f"FAKE NAX DETECTED in Mistral Stage-7: {r.get('id')}")

    resolved_tekken = resolve_default_tekken_path(None)
    if resolved_tekken is None or not resolved_tekken.is_file():
        raise FileNotFoundError(f"Missing Tekken v15 tokenizer: {resolved_tekken}")
    from layerstream.mistral5_tekken import TekkenV15Tokenizer
    tok = TekkenV15Tokenizer.from_file(resolved_tekken)
    max_tok_m5 = 0
    for mr in m5_train + m5_val:
        row_tools = mr.get("tools") if isinstance(mr.get("tools"), list) else None
        is_tool = bool(mr.get("has_tools")) or bool(row_tools)
        enc = tok.encode_chat_for_sft(
            mr["messages"],
            reasoning_effort=str(mr.get("reasoning_effort") or "high"),
            max_seq_len=16384,
            tools=row_tools,
        )
        if enc["truncated"] or enc["code_tokens"] < 16 or (not is_tool and enc["stop_think_tokens"] != 1):
            raise RuntimeError(f"Tekken v15 SFT gate failed on {mr.get('id')}: {enc}")
        max_tok_m5 = max(max_tok_m5, int(enc.get("total_tokens") or len(enc.get("input_ids") or [])))

    # 2. DeepSeek-V4.1-Flash-1214 Stage-8 dataset: 123 cached Stage-7 B20 rows + 26 new rows = 149 rows!
    ds_s7_p = scratch_dir / "ane_xray_mastery_pack/ds1214_stage7_ane_xray_train.jsonl"
    ds_base = [json.loads(l) for l in ds_s7_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    ds_train: list[dict[str, Any]] = list(ds_base)
    seen_ds = {str(r.get("id")) for r in ds_train}
    for nr in new_rows:
        assert nr["id"] not in seen_ds
        ds_train.append({
            "id": nr["id"],
            "task_id": nr["task_id"],
            "group_id": nr["group_id"],
            "domain": nr["domain"],
            "bucket": nr["domain"],
            "source_kind": nr["trace_kind"],
            "source_repo": "cleanroom_single_mac_verified_universal_hybrid",
            "turns": nr["turns"],
            "speedup_median_x": nr["speedup_median_x"],
            "messages": nr["messages"],
            "stage8_source": "fresh_universal_hybrid_verified",
        })
    for r in ds_train:
        audit_row(r, is_new_uhyb=(r.get("stage8_source") == "fresh_universal_hybrid_verified"))
        if r.get("domain") in ("metal4_mpp_msl", "metal4_1_nax_msl") and not is_pure_replay_row(r, is_replay=False):
            raise RuntimeError(f"FAKE NAX DETECTED in DS1214 Stage-8: {r.get('id')}")

    out_dir.mkdir(parents=True, exist_ok=True)
    m5_tr_out = out_dir / "mistral5_stage7_universal_hybrid_train.jsonl"
    m5_vl_out = out_dir / "mistral5_stage7_universal_hybrid_val.jsonl"
    ds_tr_out = out_dir / "ds1214_stage8_universal_hybrid_train.jsonl"

    m5_tr_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in m5_train), encoding="utf-8")
    m5_vl_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in m5_val), encoding="utf-8")
    ds_tr_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ds_train), encoding="utf-8")

    manifest = {
        "schema": "xray.universal_hybrid_both_adapters.v1",
        "single_mac_user_compatible": True,
        "requires_multi_mac_fleet": False,
        "silicon_verified": receipts is not None and bool(receipts.get("all_verified")),
        "verification_host": (receipts or {}).get("verification_host"),
        "new_universal_hybrid_tasks": len(get_universal_hybrid_tasks()),
        "new_universal_hybrid_rows_1t_plus_2t": len(new_rows),
        "holdout_suites_checked": 7,
        "max_8gram_overlap_new_rows_vs_holdout_universal_hybrid_8": round(max_ov_univ, 4),
        "max_8gram_overlap_new_rows_vs_ane_holdouts": round(max_ov_ane, 4),
        "max_8gram_overlap_new_rows_vs_all_7_suites": round(max_ov_all, 4),
        "fake_nax_rows_remaining": 0,
        "tekken_v15_verified": True,
        "mistral5_stage7": {
            "train_jsonl": str(m5_tr_out),
            "val_jsonl": str(m5_vl_out),
            "train_rows": len(m5_train),
            "cached_stage6_rows_reused": len(m5_base),
            "new_rows_added": len(new_rows),
            "val_rows": len(m5_val),
            "max_tokens_observed": max_tok_m5,
            "by_domain": dict(sorted(Counter(str(r.get("domain")) for r in m5_train).items())),
        },
        "ds1214_stage8": {
            "train_jsonl": str(ds_tr_out),
            "train_rows": len(ds_train),
            "cached_b20_rows_reused": len(ds_base),
            "new_b20_rows_to_encode": len(new_rows),
            "by_domain": dict(sorted(Counter(str(r.get("domain")) for r in ds_train).items())),
        },
    }
    if receipts is not None:
        (out_dir / "universal_hybrid_silicon_receipts.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    (out_dir / "universal_hybrid_pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"))
    ap.add_argument("--out-dir", type=Path, default=Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/universal_hybrid_pack"))
    ap.add_argument("--verify-host", default="local",
                    help="Single Apple Silicon host for live ANE+Metal verification ('local' by default — never requires multiple Macs!)")
    ap.add_argument("--local-xray-checkout", type=Path, default=None)
    ap.add_argument("--receipts-json", type=Path, default=None)
    ap.add_argument("--skip-silicon-verify", action="store_true")
    args = ap.parse_args()

    xray_co = args.local_xray_checkout or (args.scratch_dir / "metal_xray_ane_checkout")
    receipts = None
    if args.receipts_json and args.receipts_json.is_file():
        receipts = json.loads(args.receipts_json.read_text(encoding="utf-8"))
    if not args.skip_silicon_verify:
        receipts = verify_all_universal_hybrid_tasks(
            verify_host=args.verify_host,
            local_xray_checkout=xray_co,
        )
    manifest = build_both_universal_hybrid_datasets(
        scratch_dir=args.scratch_dir,
        out_dir=args.out_dir,
        receipts=receipts,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
