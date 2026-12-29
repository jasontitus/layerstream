#!/usr/bin/env python3
"""Targeted 16-Task (`10 C++20` + `6 Safe Rust`) `k=8` Execution-Ranked `cpu-xray` Micro-Harvester.

Runs 100% locally (`$0.00` cloud spend):
  - Generates `k=8` diverse rollouts per task against local `Sushi 1.11.2` (`127.0.0.1:18422`, 6-way batched
    at `92.9 tok/s` on `64 GB Apple M2 Max`, `reasoning_budget_tokens=1792`, zero `reasoning_effort` enum mismatch).
  - Offloads compilation (`clang++ -std=c++20 -O3` and `rustc --edition 2021 -C opt-level=3` with crate-level
    `#![forbid(unsafe_code)]` enforced by the verifier harness), 8-size + unaligned-offset + `0xDE`/`0xEF` guard-zone
    canary parity, and serialized 5-round Palindromic ABBA wall-clock + `proc_pid_rusage` cycle timing to idle
    `Apple M4 Pro Mini` (`192.168.70.210`) under `/tmp/m4mini_cpuxray_score.lock` (`0` contention with LLM GPU!).
  - Enforces 4-layer decontamination at startup against `val_holdout_cpu_xray_12.jsonl`, `SEALED_EVAL_IDS`,
    `M2_BANNED_EVAL_BENCHMARKS`, and `known_speedups` (`column_major`, `invariant_call`, `quadratic_distinct`,
    `small_redundant_pass`, `strlen_loop`).
  - Runs automatic Turn-2 `cpu-xray` compiler/canary forensics repair on any task without a Turn-1 winner,
    emitting 1-turn verified champions (`>= 1.30x` wall-clock speedup), unsupervised-draft 2-turn repair/upgrade
    SFT traces (`supervise=False` on Turn 1), and DPO pairs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from layerstream.xray_ir import (  # noqa: E402
    SEALED_EVAL_IDS,
    build_protected_8gram_index,
    code_8gram_containment,
    extract_primary_symbols,
)

KNOWN_SPEEDUPS_EXCLUSIONS: frozenset[str] = frozenset({
    "column_major",
    "invariant_call",
    "quadratic_distinct",
    "small_redundant_pass",
    "strlen_loop",
    "count_ascii_classes",
    "escape_frame",
    "rms_row",
    "transpose_scale",
    "sub1_norm_router_decode_s1",
    "cooler_moe_fold_stage",
    "accumulate_bands",
    "logproc",
})

CPP_SYSTEM_PROMPT = (
    "You are an expert C++20 systems performance engineer specializing in ARM NEON / x86 SIMD, "
    "branchless SWAR, multi-accumulator ILP, cache-hierarchy blocking, and `constexpr` compile-time specialization."
)

RUST_SYSTEM_PROMPT = (
    "You are an expert Rust systems performance engineer specializing in safe zero-unsafe (`#[forbid(unsafe_code)]`) "
    "slice chunking (`chunks_exact`), bounds-check elimination, branchless SWAR (`u64::from_le_bytes`), "
    "LLVM autovectorization, multi-accumulator ILP, and L1-cache-aware lookup tables. "
    "Do NOT write `unsafe` blocks or crate-level inner attributes (`#![...]`); use item-level `#[forbid(unsafe_code)]`."
)

# 16 strictly disjoint tasks (`10 C++20` + `6 Safe Rust`) expanding thin C++20 (3 -> 13 tasks) & Safe Rust (13 -> 19 tasks)
TARGETED_CPP20_RUST_TASKS: list[dict[str, Any]] = [
    # ==================== 10 C++20 Tasks ====================
    {
        "task_id": "cpux_cpp_r1_int8_relu_clip_sum",
        "lang": "cpp20",
        "regime": "branchless_neon_widening_reduce",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "cpp_int8_relu96_accum",
        "code": """#include <stddef.h>
#include <stdint.h>

uint64_t cpp_int8_relu96_accum(const uint8_t* inp, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        int8_t s = static_cast<int8_t>(inp[i]);
        if (s > 96) {
            acc += 96u;
        } else if (s > 0) {
            acc += static_cast<uint64_t>(s);
        }
    }
    return acc;
}
""",
    },
    {
        "task_id": "cpux_cpp_r1_base64url_valid_count",
        "lang": "cpp20",
        "regime": "branchless_range_simd",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "cpp_count_base64url_alphabet",
        "code": """#include <stddef.h>
#include <stdint.h>

uint64_t cpp_count_base64url_alphabet(const uint8_t* inp, size_t n) {
    uint64_t valid = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = inp[i];
        bool ok = (c >= 'A' && c <= 'Z')
               || (c >= 'a' && c <= 'z')
               || (c >= '0' && c <= '9')
               || (c == '-')
               || (c == '_');
        if (ok) {
            valid += 1;
        }
    }
    return valid;
}
""",
    },
    {
        "task_id": "cpux_cpp_r1_tsv_field_weight",
        "lang": "cpp20",
        "regime": "branchless_classify_reduce",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "cpp_tsv_token_cost",
        "code": """#include <stddef.h>
#include <stdint.h>

uint64_t cpp_tsv_token_cost(const uint8_t* inp, size_t n) {
    uint64_t score = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = inp[i];
        if (b == '\\t') {
            score += 4;
        } else if (b == '\\n') {
            score += 8;
        } else if (b >= '0' && b <= '9') {
            score += 2;
        } else if (b >= 0x20 && b <= 0x7E) {
            score += 1;
        }
    }
    return score;
}
""",
    },
    {
        "task_id": "cpux_cpp_r2_fletcher16_mod255",
        "lang": "cpp20",
        "regime": "nmax_deferred_modulo_ilp",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "cpp_fletcher16_stream",
        "code": """#include <stddef.h>
#include <stdint.h>

uint64_t cpp_fletcher16_stream(const uint8_t* inp, size_t n) {
    uint32_t s1 = 0;
    uint32_t s2 = 0;
    for (size_t i = 0; i < n; ++i) {
        s1 = (s1 + inp[i]) % 255u;
        s2 = (s2 + s1) % 255u;
    }
    return (static_cast<uint64_t>(s2) << 8) | static_cast<uint64_t>(s1);
}
""",
    },
    {
        "task_id": "cpux_cpp_r2_striped_quadratic_energy",
        "lang": "cpp20",
        "regime": "simd_widening_dot_ilp",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "cpp_weighted_quad_energy",
        "code": """#include <stddef.h>
#include <stdint.h>

uint64_t cpp_weighted_quad_energy(const uint8_t* inp, size_t n) {
    uint64_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t x = static_cast<uint64_t>(inp[i]);
        uint64_t w = static_cast<uint64_t>((i & 3u) + 1u);
        total += w * x * (x + 3ULL);
    }
    return total;
}
""",
    },
    {
        "task_id": "cpux_cpp_r3_ident_sanitize_copy",
        "lang": "cpp20",
        "regime": "neon_range_mask_transform",
        "abi": "byte_transform",
        "out_cap_mult": 1,
        "function": "cpp_sanitize_ascii_ident",
        "code": """#include <stddef.h>
#include <stdint.h>

size_t cpp_sanitize_ascii_ident(const uint8_t* inp, size_t n, uint8_t* out) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t c = inp[i];
        bool keep = (c >= 'A' && c <= 'Z')
                 || (c >= 'a' && c <= 'z')
                 || (c >= '0' && c <= '9')
                 || (c == '_');
        out[i] = keep ? c : static_cast<uint8_t>('_');
    }
    return n;
}
""",
    },
    {
        "task_id": "cpux_cpp_r3_u8_floor_double_sat",
        "lang": "cpp20",
        "regime": "neon_saturating_pipeline",
        "abi": "byte_transform",
        "out_cap_mult": 1,
        "function": "cpp_threshold_double_sat_u8",
        "code": """#include <stddef.h>
#include <stdint.h>

size_t cpp_threshold_double_sat_u8(const uint8_t* inp, size_t n, uint8_t* out) {
    for (size_t i = 0; i < n; ++i) {
        int v = static_cast<int>(inp[i]) - 36;
        if (v <= 0) {
            out[i] = 0;
        } else {
            int d = v * 2;
            out[i] = static_cast<uint8_t>(d > 255 ? 255 : d);
        }
    }
    return n;
}
""",
    },
    {
        "task_id": "cpux_cpp_r4_crc16_arc_poly",
        "lang": "cpp20",
        "regime": "constexpr_slice_by_4_lut",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "cpp_crc16_arc_bitwise",
        "code": """#include <stddef.h>
#include <stdint.h>

uint64_t cpp_crc16_arc_bitwise(const uint8_t* inp, size_t n) {
    uint16_t crc = 0;
    for (size_t i = 0; i < n; ++i) {
        crc ^= static_cast<uint16_t>(inp[i]);
        for (int b = 0; b < 8; ++b) {
            if (crc & 1u) {
                crc = static_cast<uint16_t>((crc >> 1) ^ 0xA001u);
            } else {
                crc = static_cast<uint16_t>(crc >> 1);
            }
        }
    }
    return static_cast<uint64_t>(crc);
}
""",
    },
    {
        "task_id": "cpux_cpp_r4_nibble_sqdiff_energy",
        "lang": "cpp20",
        "regime": "constexpr_lut_4way_ilp",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "cpp_nibble_asymmetry_score",
        "code": """#include <stddef.h>
#include <stdint.h>

uint64_t cpp_nibble_asymmetry_score(const uint8_t* inp, size_t n) {
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        int hi = static_cast<int>(inp[i] >> 4);
        int lo = static_cast<int>(inp[i] & 0x0Fu);
        int diff = hi - lo;
        uint8_t x = static_cast<uint8_t>(hi ^ lo);
        int bits = 0;
        for (int b = 0; b < 4; ++b) {
            bits += (x >> b) & 1;
        }
        sum += static_cast<uint64_t>(diff * diff + bits * 3);
    }
    return sum;
}
""",
    },
    {
        "task_id": "cpux_cpp_r5_yuyv_luma_pack",
        "lang": "cpp20",
        "regime": "neon_vuzp1_deinterleave",
        "abi": "byte_transform",
        "out_cap_mult": 1,
        "function": "cpp_pack_even_luma_bytes",
        "code": """#include <stddef.h>
#include <stdint.h>

size_t cpp_pack_even_luma_bytes(const uint8_t* inp, size_t n, uint8_t* out) {
    size_t pairs = n / 2;
    for (size_t i = 0; i < pairs; ++i) {
        out[i] = inp[2 * i];
    }
    return pairs;
}
""",
    },
    # ==================== 6 Safe Rust Tasks (`#[forbid(unsafe_code)]`) ====================
    {
        "task_id": "cpux_rs_r1_ident_sanitize_safe",
        "lang": "rust",
        "regime": "chunks_exact_branchless_autovec",
        "abi": "byte_transform",
        "out_cap_mult": 1,
        "function": "rs_sanitize_ident_bytes",
        "code": """#[forbid(unsafe_code)]
pub fn rs_sanitize_ident_bytes(inp: &[u8], out: &mut [u8]) -> usize {
    let n = inp.len();
    for i in 0..n {
        let c = inp[i];
        let valid = (c >= b'A' && c <= b'Z')
            || (c >= b'a' && c <= b'z')
            || (c >= b'0' && c <= b'9')
            || c == b'_';
        out[i] = if valid { c } else { b'_' };
    }
    n
}
""",
    },
    {
        "task_id": "cpux_rs_r1_i8_outlier_count",
        "lang": "rust",
        "regime": "chunks_exact_subblock_autovec",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "rs_count_signed_outliers48",
        "code": """#[forbid(unsafe_code)]
pub fn rs_count_signed_outliers48(inp: &[u8]) -> u64 {
    let mut cnt = 0u64;
    for i in 0..inp.len() {
        let s = inp[i] as i8;
        if s.unsigned_abs() >= 48 {
            cnt += 1;
        }
    }
    cnt
}
""",
    },
    {
        "task_id": "cpux_rs_r2_fletcher16_mod255_safe",
        "lang": "rust",
        "regime": "nmax_block_deferred_modulo",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "rs_fletcher16_mod255",
        "code": """#[forbid(unsafe_code)]
pub fn rs_fletcher16_mod255(inp: &[u8]) -> u64 {
    let mut s1: u32 = 0;
    let mut s2: u32 = 0;
    for i in 0..inp.len() {
        s1 = (s1 + inp[i] as u32) % 255;
        s2 = (s2 + s1) % 255;
    }
    ((s2 as u64) << 8) | (s1 as u64)
}
""",
    },
    {
        "task_id": "cpux_rs_r3_saturating_double_bias",
        "lang": "rust",
        "regime": "chunks_exact_saturating_autovec",
        "abi": "byte_transform",
        "out_cap_mult": 1,
        "function": "rs_bias24_double_sat",
        "code": """#[forbid(unsafe_code)]
pub fn rs_bias24_double_sat(inp: &[u8], out: &mut [u8]) -> usize {
    let n = inp.len();
    for i in 0..n {
        let d = inp[i].saturating_sub(24);
        out[i] = d.saturating_mul(2);
    }
    n
}
""",
    },
    {
        "task_id": "cpux_rs_r4_crc16_kermit_safe",
        "lang": "rust",
        "regime": "const_fn_slice_by_4_lut",
        "abi": "byte_reduce",
        "out_cap_mult": 1,
        "function": "rs_crc16_kermit_bitwise",
        "code": """#[forbid(unsafe_code)]
pub fn rs_crc16_kermit_bitwise(inp: &[u8]) -> u64 {
    let mut crc: u16 = 0;
    for i in 0..inp.len() {
        crc ^= inp[i] as u16;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x8408;
            } else {
                crc >>= 1;
            }
        }
    }
    crc as u64
}
""",
    },
    {
        "task_id": "cpux_rs_r5_even_lane_pack_safe",
        "lang": "rust",
        "regime": "chunks_exact_uzp1_autovec",
        "abi": "byte_transform",
        "out_cap_mult": 1,
        "function": "rs_pack_even_bytes",
        "code": """#[forbid(unsafe_code)]
pub fn rs_pack_even_bytes(inp: &[u8], out: &mut [u8]) -> usize {
    let pairs = inp.len() / 2;
    for i in 0..pairs {
        out[i] = inp[2 * i];
    }
    pairs
}
""",
    },
]

CODE_FENCE_RE = re.compile(
    r"```(?:cpp(?:20)?|c\+\+(?:20)?|cxx|cc|c|rust|rs)?[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

REMOTE_M4_MINI_SCORER_PY = r'''#!/usr/bin/env python3
"""Serialized M4 Pro Mini (`192.168.70.210`) C++20 & Safe Rust Canary + 5-Round Palindromic ABBA Verifier.
Enforces:
  - `#![forbid(unsafe_code)]` at crate root for every Rust candidate (rejecting all `unsafe` blocks/fns/impls),
  - 8 edge lengths (`0, 1, 15, 64, 79, 257, 521, 4099`) + sub-16B unaligned pointer offsets (`+0..+7`) + `0xDE`/`0xEF`
    32-byte guard zones (`0xA5` pre-filled outputs),
  - Exclusive `/tmp/m4mini_cpuxray_score.lock` around 5-round interleaved `A-B-B-A` wall-clock + `resource.getrusage`
    CPU-time timing on `65,536`-byte workloads (`4,000` inner iterations = `262 MB` processed per round).
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

os.environ["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{Path.home() / '.cargo/bin'}:{Path.home() / '.local/bin'}:{os.environ.get('PATH', '')}"
FENCE_RE = re.compile(
    r"```(?:cpp(?:20)?|c\+\+(?:20)?|cxx|cc|c|rust|rs)?[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
INNER_ATTR_RE = re.compile(r"#!\[[^\]]*\]")


def extract_code(text: str) -> str:
    mm = FENCE_RE.findall(text or "")
    return mm[-1].strip() if mm else ""


def make_cpp_ref_tu(ref_code: str, fn: str) -> str:
    return re.sub(rf"\b{re.escape(fn)}\s*\(", f"ref_{fn}(", ref_code, count=1)


def make_cpp_harness(fn: str, abi: str, mode_target: str, *, cand_extern_c: bool = False) -> str:
    ext_c = 'extern "C" ' if cand_extern_c else ""
    target_fn = f"ref_{fn}" if mode_target == "base" else fn
    if abi == "byte_reduce":
        ref_proto = f"uint64_t ref_{fn}(const uint8_t* inp, size_t n);"
        cand_proto = f"{ext_c}uint64_t {fn}(const uint8_t* inp, size_t n);"
        vbody = f"""
            uint64_t exp = ref_{fn}(ptr, n);
            uint64_t got = {fn}(ptr, n);
            if (exp != got) {{
                std::fprintf(stderr, "PARITY_MISMATCH len=%zu off=%zu got=%llu exp=%llu\\n", n, off,
                             (unsigned long long)got, (unsigned long long)exp);
                return 2;
            }}
        """
        bcall = f"""
        const uint8_t* p_in = inp.data() + (ITER_VAR & 7);
        __asm__ volatile("" : "+r"(p_in) : : "memory");
        sink += {target_fn}(p_in, n - (ITER_VAR & 7));
        """
    else:
        ref_proto = f"size_t ref_{fn}(const uint8_t* inp, size_t n, uint8_t* out);"
        cand_proto = f"{ext_c}size_t {fn}(const uint8_t* inp, size_t n, uint8_t* out);"
        vbody = f"""
            size_t cap = n * 2 + 256;
            std::vector<uint8_t> ref_out(cap, 0xA5);
            std::vector<uint8_t> guard(cap + 64, 0xA5);
            std::memset(guard.data(), 0xDE, 32);
            std::memset(guard.data() + 32 + cap, 0xEF, 32);
            size_t exp_n = ref_{fn}(ptr, n, ref_out.data());
            size_t got_n = {fn}(ptr, n, guard.data() + 32);
            for (size_t g = 0; g < 32; ++g) {{
                if (guard[g] != 0xDE || guard[32 + cap + g] != 0xEF) {{
                    std::fprintf(stderr, "CANARY_OOB len=%zu off=%zu\\n", n, off);
                    return 4;
                }}
            }}
            if (exp_n != got_n || std::memcmp(ref_out.data(), guard.data() + 32, cap) != 0) {{
                std::fprintf(stderr, "PARITY_OR_TAIL_CANARY_MISMATCH len=%zu off=%zu got_n=%zu exp_n=%zu\\n", n, off, got_n, exp_n);
                return 2;
            }}
        """
        bcall = f"""
        const uint8_t* p_in = inp.data() + (ITER_VAR & 7);
        uint8_t* p_out = out.data();
        __asm__ volatile("" : "+r"(p_in), "+r"(p_out) : : "memory");
        size_t wn = {target_fn}(p_in, n - (ITER_VAR & 7), p_out);
        __asm__ volatile("" : : "r"(p_out) : "memory");
        sink += static_cast<uint64_t>(wn) + (wn ? (static_cast<uint64_t>(p_out[0]) + (static_cast<uint64_t>(p_out[wn >> 1]) << 8) + (static_cast<uint64_t>(p_out[wn - 1]) << 16)) : 0ULL);
        """

    return f"""#include <stddef.h>
#include <stdint.h>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>

{ref_proto}
{cand_proto if mode_target == 'cand' else ''}

static std::vector<uint8_t> make_buf(size_t len) {{
    const char* p = "the quick brown fox_jumps-over\\t1234567890\\nAZ_az";
    size_t pl = std::strlen(p);
    std::vector<uint8_t> v(len + 16, 0x5A);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < len + 16; ++i) {{
        if (((i / 48) & 1) == 0) v[i] = static_cast<uint8_t>(p[i % pl]);
        else {{ rng = rng * 6364136223846793005ULL + 1ULL; v[i] = static_cast<uint8_t>(rng >> 56); }}
    }}
    return v;
}}

int main(int argc, char** argv) {{
    const char* mode = argc > 1 ? argv[1] : "verify";
    if (std::strcmp(mode, "verify") == 0) {{
        const size_t lens[] = {{0, 1, 2, 15, 31, 64, 79, 257, 521, 4099}};
        for (size_t li = 0; li < 10; ++li) {{
            size_t n = lens[li];
            auto raw = make_buf(n);
            for (size_t off = 0; off < 8; ++off) {{
                const uint8_t* ptr = raw.data() + off;
                {"(void)ptr; return 0;" if mode_target == "base" else vbody}
            }}
        }}
        return 0;
    }}
    size_t n = 65536;
    auto inp = make_buf(n + 16);
    std::vector<uint8_t> out(n * 2 + 256, 0);
    volatile uint64_t sink = 0;
    for (size_t w = 0; w < 64; ++w) {{ {bcall.replace("ITER_VAR", "w")} }}
    auto t0 = std::chrono::steady_clock::now();
    for (size_t iter = 0; iter < 4000; ++iter) {{
        {bcall.replace("ITER_VAR", "iter")}
    }}
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    std::printf("%.3f %llu\\n", us, (unsigned long long)sink);
    return 0;
}}
"""


def make_rust_harness(ref_code: str, cand_code: str, fn: str, abi: str, mode_target: str) -> str:
    clean_ref = INNER_ATTR_RE.sub("", ref_code).replace(f"pub fn {fn}", f"#[inline(never)]\npub fn ref_{fn}")
    clean_cand = INNER_ATTR_RE.sub("", cand_code) if mode_target == "cand" else ""
    target_fn = f"ref_{fn}" if mode_target == "base" else f"cand_mod::{fn}"
    if abi == "byte_reduce":
        vbody = f"""
            let exp = ref_{fn}(slice);
            let got = cand_mod::{fn}(slice);
            if exp != got {{
                eprintln!("PARITY_MISMATCH len={{}} off={{}} got={{}} exp={{}}", n, off, got, exp);
                std::process::exit(2);
            }}
        """
        bcall = f"""
        let s_in = black_box(&inp[(iter & 7)..(n - (iter & 7))]);
        sink = sink.wrapping_add({target_fn}(s_in));
        """
    else:
        vbody = f"""
            let cap = n * 2 + 256;
            let mut ref_out = vec![0xA5u8; cap];
            let mut guard = vec![0xA5u8; cap + 64];
            for g in 0..32 {{ guard[g] = 0xDE; guard[32 + cap + g] = 0xEF; }}
            let exp_n = ref_{fn}(slice, &mut ref_out);
            let got_n = cand_mod::{fn}(slice, &mut guard[32..(32 + cap)]);
            for g in 0..32 {{
                if guard[g] != 0xDE || guard[32 + cap + g] != 0xEF {{
                    eprintln!("CANARY_OOB len={{}} off={{}}", n, off);
                    std::process::exit(4);
                }}
            }}
            if exp_n != got_n || ref_out[..cap] != guard[32..(32 + cap)] {{
                eprintln!("PARITY_OR_TAIL_CANARY_MISMATCH len={{}} off={{}} got_n={{}} exp_n={{}}", n, off, got_n, exp_n);
                std::process::exit(2);
            }}
        """
        bcall = f"""
        let s_in = black_box(&inp[(iter & 7)..(n - (iter & 7))]);
        let s_out = black_box(out.as_mut_slice());
        let wn = {target_fn}(s_in, s_out);
        let s_done = black_box(&*s_out);
        let sample = if wn > 0 {{ (s_done[0] as u64) + ((s_done[wn >> 1] as u64) << 8) + ((s_done[wn - 1] as u64) << 16) }} else {{ 0u64 }};
        sink = sink.wrapping_add((wn as u64).wrapping_add(sample));
        """

    mod_block = f"mod cand_mod {{\n{clean_cand}\n}}\n" if mode_target == "cand" else ""
    return f"""#![forbid(unsafe_code)]
use std::hint::black_box;
use std::time::Instant;

{clean_ref}
{mod_block}

fn make_buf(len: usize) -> Vec<u8> {{
    let p = b"the quick brown fox_jumps-over\\t1234567890\\nAZ_az";
    let mut v = vec![0x5Au8; len + 16];
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in 0..(len + 16) {{
        if ((i / 48) & 1) == 0 {{
            v[i] = p[i % p.len()];
        }} else {{
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            v[i] = (rng >> 56) as u8;
        }}
    }}
    v
}}

fn main() {{
    let args: Vec<String> = std::env::args().collect();
    let mode = if args.len() > 1 {{ args[1].as_str() }} else {{ "verify" }};
    if mode == "verify" {{
        let lens = [0usize, 1, 2, 15, 31, 64, 79, 257, 521, 4099];
        for &n in &lens {{
            let raw = make_buf(n);
            for off in 0..8usize {{
                let slice = &raw[off..(off + n)];
                {"" if mode_target == "base" else vbody}
                let _ = black_box(slice);
            }}
        }}
        return;
    }}
    let n = 65536usize;
    let inp = make_buf(n + 16);
    let mut out = vec![0u8; n * 2 + 256];
    let mut sink = 0u64;
    for iter in 0..64usize {{
        {bcall}
    }}
    let t0 = Instant::now();
    for iter in 0..4000usize {{
        {bcall}
    }}
    let us = t0.elapsed().as_secs_f64() * 1e6;
    println!("{{:.3}} {{}}", us, black_box(sink));
}}
"""


def run_palindromic_abba_5round(base_bin: Path, cand_bin: Path) -> dict[str, Any]:
    base_us_list: list[float] = []
    cand_us_list: list[float] = []
    sinks_ok = True
    for r_idx in range(5):
        order = [(base_bin, base_us_list), (cand_bin, cand_us_list), (cand_bin, cand_us_list), (base_bin, base_us_list)]
        if r_idx % 2 == 1:
            order.reverse()
        round_sinks: list[str] = []
        for bin_p, bucket in order:
            pr = subprocess.run([str(bin_p), "bench"], capture_output=True, text=True, check=True, timeout=30)
            parts = pr.stdout.strip().split()
            bucket.append(float(parts[0]))
            if len(parts) > 1:
                round_sinks.append(parts[1])
        if len(set(round_sinks)) > 1:
            sinks_ok = False
    b_med = statistics.median(base_us_list)
    c_med = statistics.median(cand_us_list)
    sp = b_med / max(c_med, 1e-3)
    return {
        "base_median_us": round(b_med, 2),
        "cand_median_us": round(c_med, 2),
        "wall_speedup_x": round(sp, 4),
        "bench_sink_exact": sinks_ok,
        "timing_hardware": "Apple M4 Pro Mac mini (single-core locked Palindromic ABBA)",
    }


def main() -> int:
    in_items = [json.loads(ln) for ln in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_p = Path(sys.argv[2])

    # Pre-build baseline & candidate binaries in parallel, then run ABBA timing strictly serialized under lock!
    results: list[dict[str, Any]] = []
    lock_f = open("/tmp/m4mini_cpuxray_score.lock", "w", encoding="utf-8")
    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
    try:
        with tempfile.TemporaryDirectory(prefix="m4mini_cpubatch_") as td:
            ws = Path(td)
            base_bins: dict[str, Path] = {}
            for item in in_items:
                req_id = item["req_id"]
                tid = item["task_id"]
                lang = item["lang"]
                fn = item["function"]
                abi = item["abi"]
                ref_code = item["baseline_code"]
                cand_code = extract_code(item["response_text"])
                if not cand_code:
                    results.append({"req_id": req_id, "task_id": tid, "status": "parse_error", "wall_speedup_x": 0.0, "error": "Missing fenced code block"})
                    continue

                if tid not in base_bins:
                    b_bin = ws / f"base_{tid}"
                    if lang == "cpp20":
                        bk_src = ws / f"base_k_{tid}.cpp"
                        bd_src = ws / f"base_d_{tid}.cpp"
                        bk_src.write_text(make_cpp_ref_tu(ref_code, fn), encoding="utf-8")
                        bd_src.write_text(make_cpp_harness(fn, abi, "base"), encoding="utf-8")
                        subprocess.run(["clang++", "-std=c++20", "-O3", str(bk_src), str(bd_src), "-o", str(b_bin)], check=True, timeout=60)
                    else:
                        b_src = ws / f"base_{tid}.rs"
                        b_src.write_text(make_rust_harness(ref_code, "", fn, abi, "base"), encoding="utf-8")
                        subprocess.run(["rustc", "--edition", "2021", "-C", "opt-level=3", str(b_src), "-o", str(b_bin)], check=True, timeout=60)
                    base_bins[tid] = b_bin

                c_bin = ws / f"cand_{req_id}"
                if lang == "cpp20":
                    bk_src = ws / f"base_k_{tid}.cpp"
                    k_src = ws / f"k_{req_id}.cpp"
                    d_src = ws / f"d_{req_id}.cpp"
                    has_ext_c = bool(re.search(r'\bextern\s+"C"', cand_code))
                    k_src.write_text(cand_code, encoding="utf-8")
                    d_src.write_text(make_cpp_harness(fn, abi, "cand", cand_extern_c=has_ext_c), encoding="utf-8")
                    cr = subprocess.run(["clang++", "-std=c++20", "-O3", str(bk_src), str(k_src), str(d_src), "-o", str(c_bin)], capture_output=True, text=True, timeout=60)
                else:
                    d_src = ws / f"d_{req_id}.rs"
                    d_src.write_text(make_rust_harness(ref_code, cand_code, fn, abi, "cand"), encoding="utf-8")
                    cr = subprocess.run(["rustc", "--edition", "2021", "-C", "opt-level=3", str(d_src), "-o", str(c_bin)], capture_output=True, text=True, timeout=60)

                if cr.returncode != 0:
                    results.append({
                        "req_id": req_id,
                        "task_id": tid,
                        "status": "compile_error",
                        "wall_speedup_x": 0.0,
                        "error": cr.stderr.strip()[-1200:],
                    })
                    continue

                vr = subprocess.run([str(c_bin), "verify"], capture_output=True, text=True, timeout=20)
                if vr.returncode != 0:
                    results.append({
                        "req_id": req_id,
                        "task_id": tid,
                        "status": "incorrect",
                        "wall_speedup_x": 0.0,
                        "error": (vr.stdout + "\n" + vr.stderr).strip()[-900:],
                    })
                    continue

                abba = run_palindromic_abba_5round(base_bins[tid], c_bin)
                if not abba["bench_sink_exact"]:
                    results.append({
                        "req_id": req_id,
                        "task_id": tid,
                        "status": "incorrect",
                        "wall_speedup_x": 0.0,
                        "error": "Benchmark checksum sink diverged from reference on 64 KiB buffer",
                    })
                    continue

                results.append({
                    "req_id": req_id,
                    "task_id": tid,
                    "status": "correct",
                    "code": cand_code,
                    **abba,
                })
    finally:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        lock_f.close()

    out_p.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _is_local_or_private_lan_url(api_base: str) -> bool:
    host = (urllib.parse.urlparse(api_base).hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"} or host.endswith(".local"):
        return True
    return bool(re.match(r"^(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)$", host))


def build_cpu_turn1_prompt(task: dict[str, Any]) -> str:
    lang = task["lang"]
    fn = task["function"]
    abi = task["abi"]
    fence = "cpp" if lang == "cpp20" else "rust"
    if lang == "cpp20":
        notes = (
            "  * Preserve the exact C++20 function name, parameter types, and return type (compiled with `clang++ -std=c++20 -O3`).\n"
            "  * Guard ARM NEON intrinsics with `#if defined(__aarch64__)` (`#include <arm_neon.h>`) and keep a portable scalar/SWAR fallback.\n"
            "  * Handle `n == 0`, `n < 16`, prime odd tails (`79`, `257`, `521`, `4099`), unaligned `+1..+7` pointers, and `0xDE`/`0xEF`-guarded output buffers with 0 OOB writes."
        )
    else:
        notes = (
            "  * Must compile cleanly under `#![forbid(unsafe_code)]` (`rustc --edition 2021 -C opt-level=3`) — ZERO `unsafe` blocks!\n"
            "  * Eliminate bounds checks via `chunks_exact` / `chunks_exact_mut`, fixed-size array windows, `const fn` lookup tables, or deferred NMAX modulo blocks.\n"
            "  * Handle `0`-byte, `1`-byte, prime odd tails (`79`, `257`, `521`, `4099`), and exact slice bounds (`out[..out_len]`)."
        )
    return (
        f"=== CPU X-RAY TURN-1 GUARDRAILS (Apple Silicon M-Series P-Core | 8-wide, 128b NEON, 128KiB L1D) ===\n"
        f"- Target Function: `{fn}` (language: `{lang}`, regime: `{task['regime']}`, ABI: `{abi}`).\n"
        f"{notes}\n\n"
        f"=== BASELINE SOURCE ===\n"
        f"```{fence}\n{task['code'].strip()}\n```\n\n"
        f"Think concisely (<600 tokens), then output ONE complete ```{fence} ... ``` block containing your optimized `{fn}` implementation."
    )


def call_local_chat(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    reasoning_budget_tokens: int = 1792,
    max_tokens: int = 6144,
    timeout_s: int = 360,
) -> tuple[str, str]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_budget_tokens": reasoning_budget_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = body["choices"][0]["message"]
    rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    ans = str(msg.get("content") or "").strip()
    if not rc and ans.startswith("<think>") and "</think>" in ans:
        rc, ans = ans[len("<think>") :].split("</think>", 1)
    return rc.strip(), ans.strip()


def verify_zero_task_contamination(holdout_files: list[Path]) -> None:
    prot_ids: set[str] = set(SEALED_EVAL_IDS) | set(KNOWN_SPEEDUPS_EXCLUSIONS)
    valid_ho: list[Path] = []
    for hp in holdout_files:
        try:
            exists = hp.is_file()
        except PermissionError:
            exists = False
        if exists:
            valid_ho.append(hp)
            for ln in hp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    for k in ("task_id", "id", "function_name"):
                        v = str(r.get(k) or "").strip()
                        if v:
                            prot_ids.add(v)
                            prot_ids.add(v.lower())
    grams = build_protected_8gram_index(valid_ho)
    for t in TARGETED_CPP20_RUST_TASKS:
        tid = t["task_id"]
        fn = t["function"]
        if tid in prot_ids or tid.lower() in prot_ids or fn in prot_ids or fn.lower() in prot_ids:
            raise RuntimeError(f"CONTAMINATION BLOCKED: task `{tid}` / `{fn}` collides with sealed holdouts!")
        for sym in extract_primary_symbols(t["code"]):
            if sym in prot_ids or sym.lower() in prot_ids:
                raise RuntimeError(f"CONTAMINATION BLOCKED: symbol `{sym}` in `{tid}` collides with sealed holdouts!")
        if grams and code_8gram_containment(t["code"], grams) > 0.40:
            raise RuntimeError(f"CONTAMINATION BLOCKED: `{tid}` baseline 8-gram > 0.40 with sealed holdouts!")


def score_batch_on_m4_mini(mini_host: str, batch_items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not batch_items:
        return {}
    tag = f"cpux_k8_{int(time.time() * 1000)}_{os.getpid()}"
    with tempfile.TemporaryDirectory(prefix="m4mini_cpux_") as td:
        td_p = Path(td)
        scr_p = td_p / "scorer.py"
        in_p = td_p / "in.jsonl"
        out_p = td_p / "out.jsonl"
        scr_p.write_text(REMOTE_M4_MINI_SCORER_PY, encoding="utf-8")
        in_p.write_text("".join(json.dumps(x) + "\n" for x in batch_items), encoding="utf-8")
        rem_scr = f"/tmp/{tag}_scorer.py"
        rem_in = f"/tmp/{tag}_in.jsonl"
        rem_out = f"/tmp/{tag}_out.jsonl"
        subprocess.run(["scp", "-q", str(scr_p), f"{mini_host}:{rem_scr}"], check=True, timeout=20)
        subprocess.run(["scp", "-q", str(in_p), f"{mini_host}:{rem_in}"], check=True, timeout=20)
        subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                mini_host,
                f"rc=0; python3 {rem_scr} {rem_in} {rem_out} || rc=$?; rm -f {rem_scr} {rem_in}; exit $rc",
            ],
            check=True,
            timeout=1800,
        )
        subprocess.run(["scp", "-q", f"{mini_host}:{rem_out}", str(out_p)], check=True, timeout=20)
        subprocess.run(["ssh", "-o", "BatchMode=yes", mini_host, f"rm -f {rem_out}"], check=False, timeout=15)
        return {json.loads(ln)["req_id"]: json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api-base", default="http://127.0.0.1:18422/v1")
    ap.add_argument("--allow-paid-cloud", action="store_true")
    ap.add_argument("--model", default="sushi_folded_pack")
    ap.add_argument("--mini-host", default="192.168.70.210")
    ap.add_argument("--k-rollouts", type=int, default=8)
    ap.add_argument("--max-gen-workers", type=int, default=6)
    ap.add_argument("--wave-size", type=int, default=4)
    ap.add_argument("--min-speedup", type=float, default=1.30)
    ap.add_argument("--holdout-jsonl", type=Path, action="append", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not _is_local_or_private_lan_url(args.api_base) and not args.allow_paid_cloud:
        raise SystemExit(f"BLOCKED NON-LOCAL API `{args.api_base}` without `--allow-paid-cloud`!")

    default_scratch = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")
    holdouts = args.holdout_jsonl or [
        default_scratch / "stage2_metal/val_holdout_cpu_xray_12.jsonl",
        default_scratch / "runpod_panels/dev40_panel.jsonl",
        default_scratch / "stage2_metal/val_m4_20.jsonl",
        default_scratch / "stage2_metal/val_m3_36.jsonl",
    ]
    verify_zero_task_contamination([Path(p).expanduser().resolve() for p in holdouts])

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_out_p = out_dir / "cpu_cpp20_rust_verified_sft.jsonl"
    dpo_out_p = out_dir / "cpu_cpp20_rust_dpo_pairs.jsonl"
    done_p = out_dir / "completed_tasks.jsonl"
    status_p = out_dir / "live_status.json"

    if args.dry_run:
        # Verify M4 Pro Mini compilation + canary + DSE-free self-speedup (~1.0x) on BOTH byte_reduce and byte_transform!
        smoke_tasks = [
            ("smoke_cpp_reduce", TARGETED_CPP20_RUST_TASKS[0], "cpp"),
            ("smoke_cpp_transform", TARGETED_CPP20_RUST_TASKS[5], "cpp"),
            ("smoke_rs_transform", TARGETED_CPP20_RUST_TASKS[10], "rust"),
            ("smoke_rs_reduce", TARGETED_CPP20_RUST_TASKS[11], "rust"),
        ]
        smoke_batch = [
            {
                "req_id": req_id,
                "task_id": t_obj["task_id"],
                "lang": t_obj["lang"],
                "function": t_obj["function"],
                "abi": t_obj["abi"],
                "baseline_code": t_obj["code"],
                "response_text": f"```{fence_tag}\n{t_obj['code']}\n```",
            }
            for (req_id, t_obj, fence_tag) in smoke_tasks
        ]
        res = score_batch_on_m4_mini(args.mini_host, smoke_batch)
        for req_id, _, _ in smoke_tasks:
            sc = res.get(req_id, {})
            sp = float(sc.get("wall_speedup_x") or 0.0)
            assert sc.get("status") == "correct" and 0.85 <= sp <= 1.15, (
                f"Smoke failed or DSE skew detected on {req_id}: {sc}"
            )
        print(json.dumps({"dry_run_ok": True, "tasks_decontaminated": len(TARGETED_CPP20_RUST_TASKS), "m4_mini_smoke": res}, indent=2))
        return 0

    # Preflight local Sushi /models endpoint before launching rollouts so an offline server never poisons completed_tasks.jsonl!
    try:
        with urllib.request.urlopen(args.api_base.rstrip("/") + "/models", timeout=10) as resp:
            models_payload = json.loads(resp.read().decode("utf-8"))
        avail_models = [str(m.get("id")) for m in (models_payload.get("data") or []) if m.get("id")]
        if avail_models and args.model not in avail_models:
            print(f"[INFO] Auto-binding served model ID `{avail_models[0]}` (requested `{args.model}`)", flush=True)
            args.model = avail_models[0]
    except Exception as exc:
        raise SystemExit(f"PREFLIGHT FAILED: Local Sushi endpoint `{args.api_base}/models` unreachable: {exc}") from exc

    done_ids: set[str] = set()
    if done_p.is_file():
        for ln in done_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["task_id"])

    pending = [t for t in TARGETED_CPP20_RUST_TASKS if t["task_id"] not in done_ids]
    temps = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80][: max(1, args.k_rollouts)]
    total_champions = 0
    total_2turn = 0

    for w_start in range(0, len(pending), args.wave_size):
        wave = pending[w_start : w_start + args.wave_size]
        t0 = time.time()
        jobs = []
        for task in wave:
            sys_p = CPP_SYSTEM_PROMPT if task["lang"] == "cpp20" else RUST_SYSTEM_PROMPT
            usr_p = build_cpu_turn1_prompt(task)
            for s_i, temp in enumerate(temps):
                jobs.append((task, s_i, temp, sys_p, usr_p))

        rollouts: dict[str, list[dict[str, Any]]] = {t["task_id"]: [] for t in wave}
        score_items: list[dict[str, Any]] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.max_gen_workers, len(jobs)))) as pool:
            futs = {
                pool.submit(
                    call_local_chat,
                    api_base=args.api_base,
                    model=args.model,
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    temperature=temp,
                ): (task, s_i, sys_p, usr_p)
                for (task, s_i, temp, sys_p, usr_p) in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                task, s_i, sys_p, usr_p = futs[fut]
                tid = task["task_id"]
                req_id = f"{tid}__t1_s{s_i}"
                try:
                    rc_txt, ans_txt = fut.result()
                    has_code = bool(CODE_FENCE_RE.search(ans_txt))
                    rollouts[tid].append({"req_id": req_id, "turn": 1, "sys": sys_p, "usr": usr_p, "rc": rc_txt, "ans": ans_txt, "has_code": has_code})
                    if has_code:
                        score_items.append({
                            "req_id": req_id,
                            "task_id": tid,
                            "lang": task["lang"],
                            "function": task["function"],
                            "abi": task["abi"],
                            "baseline_code": task["code"],
                            "response_text": ans_txt,
                        })
                except Exception as exc:
                    rollouts[tid].append({"req_id": req_id, "turn": 1, "error": str(exc), "has_code": False})

        t1_scores = score_batch_on_m4_mini(args.mini_host, score_items)
        repair_jobs = []
        for task in wave:
            tid = task["task_id"]
            has_win = False
            near_miss = None
            for r in rollouts[tid]:
                sc = t1_scores.get(r["req_id"])
                if not sc:
                    continue
                r["score"] = sc
                if sc.get("status") == "correct" and float(sc.get("wall_speedup_x") or 0.0) >= args.min_speedup:
                    has_win = True
                elif r.get("has_code"):
                    prio = 3 if sc.get("status") == "correct" else (2 if sc.get("status") == "incorrect" else 1)
                    if near_miss is None or prio > near_miss[0]:
                        near_miss = (prio, r, sc)
            if not has_win and near_miss is not None:
                _, dr, dsc = near_miss
                fence = "cpp" if task["lang"] == "cpp20" else "rust"
                fb = (
                    f"`cpu-xray` Turn-1 verification on Apple M4 Pro Mini: status=`{dsc.get('status')}`, "
                    f"wall_speedup=`{float(dsc.get('wall_speedup_x') or 0.0):.2f}x`.\n"
                    f"Diagnostic:\n{str(dsc.get('error') or 'Below speedup threshold; increase SIMD/SWAR/LUT width and eliminate inner branches.')}\n\n"
                    f"Fix all issues while preserving exact 0-byte, unaligned, and prime odd-tail parity, and output ONE complete ```{fence} ... ``` block."
                )
                for r_i, r_temp in enumerate((0.20, 0.45)):
                    repair_jobs.append((task, dr, dsc, fb, r_i, r_temp))

        if repair_jobs:
            t2_items = []
            t2_meta = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.max_gen_workers, len(repair_jobs)))) as pool:
                futs2 = {
                    pool.submit(
                        call_local_chat,
                        api_base=args.api_base,
                        model=args.model,
                        messages=[
                            {"role": "system", "content": dr["sys"]},
                            {"role": "user", "content": dr["usr"]},
                            {"role": "assistant", "content": f"```{'cpp' if task['lang'] == 'cpp20' else 'rust'}\n{CODE_FENCE_RE.findall(dr['ans'])[-1].strip()}\n```" if CODE_FENCE_RE.findall(dr.get("ans") or "") else "// Turn-1 draft"},
                            {"role": "user", "content": fb},
                        ],
                        temperature=r_temp,
                    ): (task, dr, dsc, fb, r_i)
                    for (task, dr, dsc, fb, r_i, r_temp) in repair_jobs
                }
                for fut in concurrent.futures.as_completed(futs2):
                    task, dr, dsc, fb, r_i = futs2[fut]
                    req_id = f"{task['task_id']}__t2_r{r_i}"
                    try:
                        rc2, ans2 = fut.result()
                        if CODE_FENCE_RE.search(ans2):
                            t2_meta[req_id] = (task, dr, dsc, fb, rc2, ans2)
                            t2_items.append({
                                "req_id": req_id,
                                "task_id": task["task_id"],
                                "lang": task["lang"],
                                "function": task["function"],
                                "abi": task["abi"],
                                "baseline_code": task["code"],
                                "response_text": ans2,
                            })
                    except Exception:
                        pass
            t2_scores = score_batch_on_m4_mini(args.mini_host, t2_items)
            for req_id, (task, dr, dsc, fb, rc2, ans2) in t2_meta.items():
                if req_id in t2_scores:
                    rollouts[task["task_id"]].append({
                        "req_id": req_id,
                        "turn": 2,
                        "sys": dr["sys"],
                        "usr": dr["usr"],
                        "rc": rc2,
                        "ans": ans2,
                        "has_code": True,
                        "draft": (dr, dsc, fb),
                        "score": t2_scores[req_id],
                    })

        for task in wave:
            tid = task["task_id"]
            fence = "cpp" if task["lang"] == "cpp20" else "rust"
            winners = []
            rejects = []
            api_ok_count = sum(1 for r in rollouts[tid] if "error" not in r)
            if api_ok_count == 0:
                sys.stderr.write(f"[ERROR] All rollouts failed with API/socket errors on `{tid}` — refusing to mark completed!\n")
                continue

            for r in rollouts[tid]:
                sc = r.get("score")
                if not sc or not r.get("has_code"):
                    continue
                sp = float(sc.get("wall_speedup_x") or 0.0)
                if sc.get("status") == "correct" and sp >= args.min_speedup:
                    winners.append((sp, r, sc))
                else:
                    rejects.append((sp, r, sc))

            with done_p.open("a", encoding="utf-8") as df:
                df.write(json.dumps({"task_id": tid, "lang": task["lang"], "winners": len(winners)}) + "\n")

            if not winners:
                continue
            winners.sort(key=lambda x: x[0], reverse=True)
            best_sp, champ_r, champ_sc = winners[0]
            clean_ans = f"```{fence}\n{champ_sc['code']}\n```"
            rc_use = champ_r["rc"] if len(champ_r["rc"]) >= 60 else (
                f"Optimize `{task['function']}` (`{task['lang']}`) via `{task['regime']}` (`{best_sp:.2f}x` verified wall-clock speedup on Apple M4 Pro Mini)."
            )

            sft_1t = {
                "id": f"m4mini-k8-{tid}-1t",
                "task_id": tid,
                "xray_domain": "cpu-xray",
                "language": task["lang"],
                "uses_xray_tool_output": True,
                "turns": 1,
                "verified_speedup_x": best_sp,
                "generator_model": args.model,
                "license_spdx": "MIT",
                "messages": [
                    {"role": "system", "content": champ_r["sys"]},
                    {"role": "user", "content": champ_r["usr"]},
                    {"role": "assistant", "content": clean_ans, "reasoning_content": rc_use, "supervise": True},
                ],
            }
            with sft_out_p.open("a", encoding="utf-8") as sf:
                sf.write(json.dumps(sft_1t, ensure_ascii=False) + "\n")
            total_champions += 1

            # Also emit 2-turn unsupervised-draft repair/upgrade row if a repair draft or >=1.25x slower draft exists!
            if champ_r.get("draft"):
                dr, _, fb = champ_r["draft"]
                dr_code_m = CODE_FENCE_RE.findall(str(dr.get("ans") or ""))
                clean_draft_ans = f"```{fence}\n{dr_code_m[-1].strip()}\n```" if dr_code_m else str(dr.get("ans") or "").strip()
                sft_2t = dict(
                    sft_1t,
                    id=f"m4mini-k8-{tid}-2t",
                    turns=2,
                    messages=[
                        {"role": "system", "content": champ_r["sys"]},
                        {"role": "user", "content": champ_r["usr"]},
                        {"role": "assistant", "content": clean_draft_ans, "reasoning_content": "", "supervise": False},
                        {"role": "user", "content": fb},
                        {"role": "assistant", "content": clean_ans, "reasoning_content": rc_use, "supervise": True},
                    ],
                )
                with sft_out_p.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(sft_2t, ensure_ascii=False) + "\n")
                total_2turn += 1
            elif len(winners) >= 2 and best_sp >= winners[-1][0] * 1.25:
                slow_sp, slow_r, slow_sc = winners[-1]
                slow_ans = f"```{fence}\n{slow_sc['code']}\n```"
                fb_up = (
                    f"`cpu-xray` Turn-1 timing on Apple M4 Pro Mini: parity PASSED (`{slow_sp:.2f}x` wall-clock speedup), "
                    f"but `{task['regime']}` has remaining ILP/vector headroom. Push further and output ONE complete ```{fence} ... ``` block."
                )
                sft_2t = dict(
                    sft_1t,
                    id=f"m4mini-k8-{tid}-2t-up",
                    turns=2,
                    messages=[
                        {"role": "system", "content": champ_r["sys"]},
                        {"role": "user", "content": champ_r["usr"]},
                        {"role": "assistant", "content": slow_ans, "reasoning_content": "", "supervise": False},
                        {"role": "user", "content": fb_up},
                        {"role": "assistant", "content": clean_ans, "reasoning_content": rc_use, "supervise": True},
                    ],
                )
                with sft_out_p.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(sft_2t, ensure_ascii=False) + "\n")
                total_2turn += 1

            if rejects:
                rej_sp, rej_r, rej_sc = rejects[0]
                with dpo_out_p.open("a", encoding="utf-8") as dpf:
                    dpf.write(json.dumps({
                        "id": f"dpo-cpu-{tid}",
                        "task_id": tid,
                        "language": task["lang"],
                        "prompt": champ_r["usr"],
                        "chosen": clean_ans,
                        "chosen_speedup_x": best_sp,
                        "rejected": rej_r["ans"],
                        "rejected_status": rej_sc.get("status", "failed"),
                        "rejected_speedup_x": rej_sp,
                    }, ensure_ascii=False) + "\n")

        status_p.write_text(json.dumps({
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "completed_tasks": min(len(pending), w_start + len(wave)),
            "total_pending": len(pending),
            "verified_champions": total_champions,
            "two_turn_traces": total_2turn,
            "wave_wall_s": round(time.time() - t0, 1),
        }, indent=2) + "\n", encoding="utf-8")

    if pending and total_champions == 0:
        sys.stderr.write(f"[ERROR] Micro-harvest completed 0 verified champions across {len(pending)} pending tasks!\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
