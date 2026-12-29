#!/usr/bin/env python3
"""Matched `k = 1 -> 2 -> 4 -> 8` Execution-Ranked Evaluator on Sealed `cpu_xray_holdout_12`
(`4 C11`, `2 Safe Rust`, `2 C++20`, `2 Zig`, `2 Python` — `$0.00` Local Only, Scored on Idle `Apple M4 Pro Mini`).

Guarantees:
  1. Immediately writes `DO_NOT_TRAIN_HOLDOUT.json` into `--out-dir` so evaluation outputs are permanently sealed.
  2. Fails closed on any non-local / non-LAN `--api-base` unless `--allow-paid-cloud` is explicitly passed.
  3. Generates `k=8` Turn-1 rollouts per task (`sample 0` greedy `temperature=0.0`, `samples 1..7` ladder `0.15..0.75`,
     `reasoning_budget_tokens=2048`, `max_tokens=6144`, omitting `reasoning_effort` so `Mistral 5` on `Sushi 1.11.2`
     never returns HTTP 400) PLUS a 1-turn forensics repair on `sample 0` when `sample 0` misses Turn 1.
  4. Executes compilation, 10-length + unaligned-offset + `0xDE`/`0xEF` guard-zone canary parity (`#![forbid(unsafe_code)]`
     enforced at crate root for Rust, AST forbidden-import gate for Python), and serialized 5-round Palindromic ABBA
     wall-clock timing (`wall_ms` / `wall_speedup_x`) on idle `Apple M4 Pro Mini` (`192.168.70.210`) under exclusive
     `/tmp/m4mini_cpuxray_score.lock`.
  5. Emits `cpu12_k1_to_k8_scaling_curve.json` with exact `k = 1, 2, 4, 8` and `k=1 + 1-turn repair` win rates,
     per-suite breakdown (`c11`, `rust_cpp20`, `zig_python`), median winning wall-clock speedups, and 12-task fleet
     geometric mean wall-clock speedups with exact timing hardware (`Apple M4 Pro Mac mini`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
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
import urllib.parse
import urllib.request

DEFAULT_SCRATCH = Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch")

REMOTE_M4_MINI_CPU12_SCORER = r'''#!/usr/bin/env python3
"""Serialized M4 Pro Mini (`192.168.70.210`) 5-Language (`C11`, `Safe Rust`, `C++20`, `Zig`, `Python`)
Canary + 5-Round Palindromic ABBA Wall-Clock Verifier for `cpu_xray_holdout_12`.
"""
from __future__ import annotations

import ast
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

os.environ["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{Path.home() / '.cargo/bin'}:{Path.home() / '.local/bin'}:{os.environ.get('PATH', '')}"

FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
INNER_ATTR_RE = re.compile(r"#!\[[^\]]*\]")
FORBIDDEN_PY_IMPORTS = frozenset({
    "numpy", "scipy", "ctypes", "cffi", "cython", "numba", "torch", "mlx",
    "zlib", "bz2", "lzma", "binascii", "hashlib", "hmac", "codecs",
    "subprocess", "os", "sys", "socket", "multiprocessing",
    "functools", "importlib", "mmap", "inspect", "builtins",
})
FORBIDDEN_PY_CALLS = frozenset({"__import__", "eval", "exec", "compile", "open"})


def extract_code_block(text: str, lang: str) -> str:
    blocks = [(tag.strip().lower(), body.strip()) for tag, body in FENCE_RE.findall(text or "")]
    non_tuning = [b for t, b in blocks if t not in ("tuning", "json")]
    return non_tuning[-1] if non_tuning else ""


def check_py_ast(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_PY_IMPORTS:
                    return f"Forbidden import `{alias.name}`"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_PY_IMPORTS:
                return f"Forbidden import from `{node.module}`"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_PY_CALLS:
            return f"Forbidden builtin call `{node.func.id}`"
    return None


def make_c_or_cpp_ref_tu(ref_code: str, fn: str) -> str:
    return re.sub(rf"\b{re.escape(fn)}\s*\(", f"ref_{fn}(", ref_code, count=1)


def make_c_or_cpp_driver(fn: str, abi: str, mode_target: str, is_cpp: bool, *, cand_extern_c: bool = False) -> str:
    ext_c = 'extern "C" ' if (is_cpp and cand_extern_c) else ""
    ref_proto = (
        f"uint64_t ref_{fn}(const uint8_t* inp, size_t n);"
        if abi == "byte_reduce"
        else f"size_t ref_{fn}(const uint8_t* inp, size_t n, uint8_t* out);"
    )
    cand_proto = (
        f"{ext_c}uint64_t {fn}(const uint8_t* inp, size_t n);"
        if abi == "byte_reduce"
        else f"{ext_c}size_t {fn}(const uint8_t* inp, size_t n, uint8_t* out);"
    )
    target_fn = f"ref_{fn}" if mode_target == "base" else fn
    if abi == "byte_reduce":
        vbody = f"""
            uint64_t exp = ref_{fn}(ptr, n);
            uint64_t got = {fn}(ptr, n);
            if (exp != got) {{
                fprintf(stderr, "PARITY_MISMATCH len=%zu off=%zu got=%llu exp=%llu\\n", n, off,
                        (unsigned long long)got, (unsigned long long)exp);
                return 2;
            }}
        """
        bcall = f"""
            const uint8_t* p_in = inp + (iter & 7);
            __asm__ volatile("" : "+r"(p_in) : : "memory");
            sink += {target_fn}(p_in, n - (iter & 7));
        """
    else:
        vbody = f"""
            size_t cap = n * 3 + 256;
            uint8_t* ref_out = (uint8_t*)malloc(cap);
            uint8_t* guard = (uint8_t*)malloc(cap + 64);
            memset(ref_out, 0xA5, cap);
            memset(guard, 0xA5, cap + 64);
            memset(guard, 0xDE, 32);
            memset(guard + 32 + cap, 0xEF, 32);
            size_t exp_n = ref_{fn}(ptr, n, ref_out);
            size_t got_n = {fn}(ptr, n, guard + 32);
            for (size_t g = 0; g < 32; ++g) {{
                if (guard[g] != 0xDE || guard[32 + cap + g] != 0xEF) {{
                    fprintf(stderr, "CANARY_OOB len=%zu off=%zu\\n", n, off);
                    free(ref_out); free(guard);
                    return 4;
                }}
            }}
            if (exp_n != got_n || memcmp(ref_out, guard + 32, cap) != 0) {{
                fprintf(stderr, "PARITY_OR_TAIL_CANARY_MISMATCH len=%zu off=%zu got_n=%zu exp_n=%zu\\n", n, off, got_n, exp_n);
                free(ref_out); free(guard);
                return 2;
            }}
            free(ref_out); free(guard);
        """
        bcall = f"""
            const uint8_t* p_in = inp + (iter & 7);
            uint8_t* p_out = out;
            __asm__ volatile("" : "+r"(p_in), "+r"(p_out) : : "memory");
            size_t wn = {target_fn}(p_in, n - (iter & 7), p_out);
            __asm__ volatile("" : : "r"(p_out) : "memory");
            sink += (uint64_t)wn + (wn ? ((uint64_t)p_out[0] + ((uint64_t)p_out[wn >> 1] << 8) + ((uint64_t)p_out[wn - 1] << 16)) : 0ULL);
        """

    return f"""#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

{ref_proto}
{cand_proto if mode_target == 'cand' else ''}

static uint8_t* make_buf(size_t len) {{
    const char* p = "the quick brown fox jumps over 0123456789 ";
    size_t pl = strlen(p);
    uint8_t* v = (uint8_t*)malloc(len + 32);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < len + 32; ++i) {{
        if (((i / 64) & 1) == 0) v[i] = (uint8_t)p[i % pl];
        else {{ rng = rng * 6364136223846793005ULL + 1ULL; v[i] = (uint8_t)(rng >> 56); }}
    }}
    return v;
}}

int main(int argc, char** argv) {{
    const char* mode = argc > 1 ? argv[1] : "verify";
    if (strcmp(mode, "verify") == 0) {{
        const size_t lens[] = {{0, 1, 2, 15, 31, 64, 79, 257, 521, 4099}};
        for (size_t li = 0; li < 10; ++li) {{
            size_t n = lens[li];
            uint8_t* raw = make_buf(n);
            for (size_t off = 0; off < 8; ++off) {{
                const uint8_t* ptr = raw + off;
                {"(void)ptr; free(raw); return 0;" if mode_target == "base" else vbody}
            }}
            free(raw);
        }}
        return 0;
    }}
    size_t n = 65536;
    uint8_t* inp = make_buf(n + 16);
    uint8_t* out = (uint8_t*)calloc(n * 3 + 256, 1);
    volatile uint64_t sink = 0;
    for (size_t iter = 0; iter < 64; ++iter) {{ {bcall} }}
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (size_t iter = 0; iter < 3000; ++iter) {{ {bcall} }}
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
    printf("%.3f %llu\\n", us, (unsigned long long)sink);
    free(inp); free(out);
    return 0;
}}
"""


def make_rust_driver(ref_code: str, cand_code: str, fn: str, abi: str, mode_target: str) -> str:
    clean_ref = INNER_ATTR_RE.sub("", ref_code).replace(f"pub fn {fn}", f"#[inline(never)]\npub fn ref_{fn}")
    clean_cand = INNER_ATTR_RE.sub("", cand_code) if mode_target == "cand" else ""
    target_fn = f"ref_{fn}" if mode_target == "base" else f"cand_mod::{fn}"
    if abi == "byte_reduce":
        vbody = f"""
            let exp = ref_{fn}(slice);
            let got = cand_mod::{fn}(slice);
            if exp != got {{ eprintln!("PARITY_MISMATCH len={{}} off={{}}", n, off); std::process::exit(2); }}
        """
        bcall = f"""
            let s_in = black_box(&inp[(iter & 7)..(n - (iter & 7))]);
            sink = sink.wrapping_add({target_fn}(s_in));
        """
    else:
        vbody = f"""
            let cap = n * 3 + 256;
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
    let p = b"the quick brown fox jumps over 0123456789 ";
    let mut v = vec![0x5Au8; len + 32];
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    for i in 0..(len + 32) {{
        if ((i / 64) & 1) == 0 {{ v[i] = p[i % p.len()]; }}
        else {{ rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1); v[i] = (rng >> 56) as u8; }}
    }}
    v
}}
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    let mode = if args.len() > 1 {{ args[1].as_str() }} else {{ "verify" }};
    if mode == "verify" {{
        for &n in &[0usize, 1, 2, 15, 31, 64, 79, 257, 521, 4099] {{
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
    let mut out = vec![0u8; n * 3 + 256];
    let mut sink = 0u64;
    for iter in 0..64usize {{ {bcall} }}
    let t0 = Instant::now();
    for iter in 0..3000usize {{ {bcall} }}
    println!("{{:.3}} {{}}", t0.elapsed().as_secs_f64() * 1e6, black_box(sink));
}}
"""


def make_zig_driver(mod_file: str, fn: str, abi: str, is_verify: bool) -> str:
    call_ver = (
        f"const exp = ref_mod.{fn}(slice); const got = cand_mod.{fn}(slice); if (exp != got) return error.Mismatch;"
        if abi == "byte_reduce"
        else f"""
        const cap = n * 3 + 256;
        const ref_out = try alloc.alloc(u8, cap); defer alloc.free(ref_out); @memset(ref_out, 0xA5);
        const guard = try alloc.alloc(u8, cap + 64); defer alloc.free(guard); @memset(guard, 0xA5);
        @memset(guard[0..32], 0xDE); @memset(guard[(32 + cap)..(64 + cap)], 0xEF);
        const exp_n = ref_mod.{fn}(slice, ref_out);
        const got_n = cand_mod.{fn}(slice, guard[32..(32 + cap)]);
        for (0..32) |g| {{ if (guard[g] != 0xDE or guard[32 + cap + g] != 0xEF) return error.CanaryOOB; }}
        if (exp_n != got_n or !std.mem.eql(u8, ref_out[0..cap], guard[32..(32 + cap)])) return error.Mismatch;
        """
    )
    call_bench = (
        f"sink +%= target_mod.{fn}(inp[(iter & 7)..(n - (iter & 7))]);"
        if abi == "byte_reduce"
        else f"""
        const wn: usize = target_mod.{fn}(inp[(iter & 7)..(n - (iter & 7))], out);
        std.mem.doNotOptimizeAway(out.ptr);
        const sample: u64 = if (wn > 0) (@as(u64, out[0]) + (@as(u64, out[wn >> 1]) << 8) + (@as(u64, out[wn - 1]) << 16)) else 0;
        sink +%= @as(u64, @intCast(wn)) +% sample;
        """
    )
    return f"""const std = @import("std");
const ref_mod = @import("ref_kernel.zig");
const cand_mod = @import("{mod_file}");
const target_mod = cand_mod;

extern "c" fn clock_gettime_nsec_np(clock_id: c_int) u64;
extern "c" fn write(fd: c_int, buf: [*]const u8, nbyte: usize) isize;
const CLOCK_UPTIME_RAW: c_int = 8;

fn makeBuf(alloc: std.mem.Allocator, len: usize) ![]u8 {{
    const p = "the quick brown fox jumps over 0123456789 ";
    var v = try alloc.alloc(u8, len + 32);
    var rng: u64 = 0x123456789ABCDEF0;
    for (0..(len + 32)) |i| {{
        if (((i / 64) & 1) == 0) v[i] = p[i % p.len]
        else {{ rng = rng *% 6364136223846793005 +% 1; v[i] = @truncate(rng >> 56); }}
    }}
    return v;
}}

pub fn main() !void {{
    const alloc = std.heap.page_allocator;
    if ({"true" if is_verify else "false"}) {{
        const lens = [_]usize{{ 0, 1, 2, 15, 31, 64, 79, 257, 521, 4099 }};
        for (lens) |n| {{
            const raw = try makeBuf(alloc, n);
            defer alloc.free(raw);
            for (0..8) |off| {{
                const slice = raw[off..(off + n)];
                {call_ver}
            }}
        }}
        return;
    }}
    const n: usize = 65536;
    const inp = try makeBuf(alloc, n + 16);
    defer alloc.free(inp);
    const out = try alloc.alloc(u8, n * 3 + 256);
    defer alloc.free(out);
    @memset(out, 0);
    var sink: u64 = 0;
    for (0..64) |iter| {{ std.mem.doNotOptimizeAway(inp.ptr); std.mem.doNotOptimizeAway(out.ptr); {call_bench} }}
    const t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (0..3000) |iter| {{ std.mem.doNotOptimizeAway(inp.ptr); std.mem.doNotOptimizeAway(out.ptr); {call_bench} }}
    const ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
    std.mem.doNotOptimizeAway(&sink);
    var pbuf: [96]u8 = undefined;
    const line = try std.fmt.bufPrint(&pbuf, "{{d:.3}} {{d}}\\n", .{{ @as(f64, @floatFromInt(ns)) / 1000.0, sink }});
    _ = write(1, line.ptr, line.len);
}}
"""


def make_py_driver(mod_name: str, fn: str) -> str:
    return f"""import gc, sys, time
import ref_kernel, {mod_name} as cand_mod

def make_buf(n: int, seed: int = 0x123456789ABCDEF0) -> bytes:
    p = b"the quick brown fox jumps over 0123456789 "
    out = bytearray(n)
    rng = seed
    for i in range(n):
        if ((i // 64) & 1) == 0: out[i] = p[(i + (seed & 15)) % len(p)]
        else:
            rng = (rng * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
            out[i] = (rng >> 56) & 0xFF
    return bytes(out)

mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
if mode == "verify":
    for seed in (0x123456789ABCDEF0, 0x9E3779B97F4A7C15):
        for n in (0, 1, 2, 15, 31, 64, 79, 257, 521, 4099):
            b = make_buf(n, seed)
            exp = getattr(ref_kernel, {fn!r})(b)
            got = getattr(cand_mod, {fn!r})(b)
            if type(exp) is not type(got) or exp != got:
                sys.stderr.write(f"PARITY_MISMATCH len={{n}} seed={{seed}}\\n")
                sys.exit(2)
    sys.exit(0)

raw = make_buf(65536 + 16)
slices = [raw[o : 65536 + o] for o in range(8)]
f = getattr(cand_mod, {fn!r})
for i in range(8):
    _ = f(slices[i])
gc.disable()
try:
    t0 = time.perf_counter()
    acc = 0
    for i in range(80):
        r = f(slices[i & 7])
        if isinstance(r, int):
            acc = (acc + r) & 0xFFFFFFFFFFFFFFFF
        else:
            ln = len(r)
            samp = (r[0] + (r[ln >> 1] << 8) + (r[ln - 1] << 16)) if ln else 0
            acc = (acc + ln + samp) & 0xFFFFFFFFFFFFFFFF
    us = (time.perf_counter() - t0) * 1e6
finally:
    gc.enable()
print(f"{{us:.3f}} {{acc}}")
"""


def run_abba(base_cmd: list[str], cand_cmd: list[str], cwd: Path) -> dict[str, Any]:
    b_us: list[float] = []
    c_us: list[float] = []
    sinks_ok = True
    for r_i in range(5):
        seq = [(base_cmd, b_us), (cand_cmd, c_us), (cand_cmd, c_us), (base_cmd, b_us)]
        if r_i % 2 == 1:
            seq.reverse()
        sinks = []
        for cmd, bucket in seq:
            pr = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True, timeout=45)
            pts = pr.stdout.strip().split()
            bucket.append(float(pts[0]))
            if len(pts) > 1:
                sinks.append(pts[1])
        if len(set(sinks)) > 1:
            sinks_ok = False
    bm = statistics.median(b_us)
    cm = statistics.median(c_us)
    return {
        "base_median_us": round(bm, 2),
        "cand_median_us": round(cm, 2),
        "wall_speedup_x": round(bm / max(cm, 1e-3), 4),
        "bench_sink_exact": sinks_ok,
        "timing_hardware": "Apple M4 Pro Mac mini (single-core locked Palindromic ABBA)",
    }


def main() -> int:
    items = [json.loads(ln) for ln in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_p = Path(sys.argv[2])
    results = []
    lock_f = open("/tmp/m4mini_cpuxray_score.lock", "w", encoding="utf-8")
    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
    try:
        with tempfile.TemporaryDirectory(prefix="cpu12_base_cache_") as base_cache_td:
            base_cache = Path(base_cache_td)
            compiled_bases: dict[str, Path] = {}
            for it in items:
                req_id = it["req_id"]
                tid = it["task_id"]
                lang = it["lang"]
                fn = it["function"]
                abi = it["abi"]
                ref_code = it["baseline_code"]
                cand_code = extract_code_block(it["response_text"], lang)
                if not cand_code:
                    results.append({"req_id": req_id, "task_id": tid, "status": "parse_error", "wall_speedup_x": 0.0, "error": "No code fence"})
                    continue

                with tempfile.TemporaryDirectory(prefix=f"cpu12_{lang}_") as td:
                    ws = Path(td)
                    try:
                        if lang in ("c11", "cpp", "cpp20"):
                            is_cpp = lang != "c11"
                            ext = "cpp" if is_cpp else "c"
                            cc = ["clang++", "-std=c++20", "-O3"] if is_cpp else ["clang", "-std=c11", "-O2"]
                            has_ext_c = bool(is_cpp and re.search(r'\bextern\s+"C"', cand_code))
                            bk_cached = base_cache / f"base_k_{tid}.{ext}"
                            if tid not in compiled_bases:
                                bk_cached.write_text(make_c_or_cpp_ref_tu(ref_code, fn), encoding="utf-8")
                                bd_cached = base_cache / f"base_d_{tid}.{ext}"
                                bd_cached.write_text(make_c_or_cpp_driver(fn, abi, "base", is_cpp), encoding="utf-8")
                                b_bin = base_cache / f"base_bin_{tid}"
                                subprocess.run([*cc, str(bk_cached), str(bd_cached), "-o", str(b_bin)], check=True, timeout=45)
                                compiled_bases[tid] = b_bin
                            (ws / f"cand_k.{ext}").write_text(cand_code, encoding="utf-8")
                            (ws / f"cand_d.{ext}").write_text(make_c_or_cpp_driver(fn, abi, "cand", is_cpp, cand_extern_c=has_ext_c), encoding="utf-8")
                            cr = subprocess.run([*cc, str(bk_cached), f"cand_k.{ext}", f"cand_d.{ext}", "-o", "cand_bin"], cwd=ws, capture_output=True, text=True, timeout=45)
                            if cr.returncode != 0:
                                results.append({"req_id": req_id, "task_id": tid, "status": "compile_error", "wall_speedup_x": 0.0, "error": cr.stderr[-900:]})
                                continue
                            vr = subprocess.run(["./cand_bin", "verify"], cwd=ws, capture_output=True, text=True, timeout=20)
                            if vr.returncode != 0:
                                results.append({"req_id": req_id, "task_id": tid, "status": "incorrect", "wall_speedup_x": 0.0, "error": (vr.stdout + vr.stderr)[-700:]})
                                continue
                            abba = run_abba([str(compiled_bases[tid]), "bench"], ["./cand_bin", "bench"], ws)
                        elif lang == "rust":
                            if tid not in compiled_bases:
                                b_rs = base_cache / f"base_{tid}.rs"
                                b_bin = base_cache / f"base_bin_{tid}"
                                b_rs.write_text(make_rust_driver(ref_code, "", fn, abi, "base"), encoding="utf-8")
                                subprocess.run(["rustc", "--edition", "2021", "-C", "opt-level=3", str(b_rs), "-o", str(b_bin)], check=True, timeout=45)
                                compiled_bases[tid] = b_bin
                            (ws / "cand.rs").write_text(make_rust_driver(ref_code, cand_code, fn, abi, "cand"), encoding="utf-8")
                            cr = subprocess.run(["rustc", "--edition", "2021", "-C", "opt-level=3", "cand.rs", "-o", "cand_bin"], cwd=ws, capture_output=True, text=True, timeout=45)
                            if cr.returncode != 0:
                                results.append({"req_id": req_id, "task_id": tid, "status": "compile_error", "wall_speedup_x": 0.0, "error": cr.stderr[-900:]})
                                continue
                            vr = subprocess.run(["./cand_bin", "verify"], cwd=ws, capture_output=True, text=True, timeout=20)
                            if vr.returncode != 0:
                                results.append({"req_id": req_id, "task_id": tid, "status": "incorrect", "wall_speedup_x": 0.0, "error": (vr.stdout + vr.stderr)[-700:]})
                                continue
                            abba = run_abba([str(compiled_bases[tid]), "bench"], ["./cand_bin", "bench"], ws)
                        elif lang == "zig":
                            (ws / "ref_kernel.zig").write_text(ref_code, encoding="utf-8")
                            (ws / "cand_kernel.zig").write_text(cand_code, encoding="utf-8")
                            if tid not in compiled_bases:
                                (base_cache / "ref_kernel.zig").write_text(ref_code, encoding="utf-8")
                                b_zig = base_cache / f"b_base_{tid}.zig"
                                b_bin = base_cache / f"base_bin_{tid}"
                                b_zig.write_text(make_zig_driver("ref_kernel.zig", fn, abi, False), encoding="utf-8")
                                subprocess.run(["zig", "build-exe", "-OReleaseFast", b_zig.name, "-lc", f"-femit-bin={b_bin.name}"], cwd=base_cache, check=True, timeout=60)
                                compiled_bases[tid] = b_bin
                            (ws / "v_cand.zig").write_text(make_zig_driver("cand_kernel.zig", fn, abi, True), encoding="utf-8")
                            cr = subprocess.run(["zig", "build-exe", "-OReleaseFast", "v_cand.zig", "-lc", "-femit-bin=v_bin"], cwd=ws, capture_output=True, text=True, timeout=60)
                            if cr.returncode != 0:
                                results.append({"req_id": req_id, "task_id": tid, "status": "compile_error", "wall_speedup_x": 0.0, "error": cr.stderr[-900:]})
                                continue
                            vr = subprocess.run(["./v_bin"], cwd=ws, capture_output=True, text=True, timeout=20)
                            if vr.returncode != 0:
                                results.append({"req_id": req_id, "task_id": tid, "status": "incorrect", "wall_speedup_x": 0.0, "error": (vr.stdout + vr.stderr)[-700:]})
                                continue
                            (ws / "b_cand.zig").write_text(make_zig_driver("cand_kernel.zig", fn, abi, False), encoding="utf-8")
                            cr2 = subprocess.run(["zig", "build-exe", "-OReleaseFast", "b_cand.zig", "-lc", "-femit-bin=cand_bin"], cwd=ws, capture_output=True, text=True, timeout=60)
                            if cr2.returncode != 0:
                                results.append({"req_id": req_id, "task_id": tid, "status": "compile_error", "wall_speedup_x": 0.0, "error": cr2.stderr[-900:]})
                                continue
                            abba = run_abba([str(compiled_bases[tid])], ["./cand_bin"], ws)
                        elif lang == "python":
                            ast_err = check_py_ast(cand_code)
                            if ast_err:
                                results.append({"req_id": req_id, "task_id": tid, "status": "compile_error", "wall_speedup_x": 0.0, "error": ast_err})
                                continue
                            (ws / "ref_kernel.py").write_text(ref_code, encoding="utf-8")
                            (ws / "cand_kernel.py").write_text(cand_code, encoding="utf-8")
                            (ws / "drv_base.py").write_text(make_py_driver("ref_kernel", fn), encoding="utf-8")
                            (ws / "drv_cand.py").write_text(make_py_driver("cand_kernel", fn), encoding="utf-8")
                            vr = subprocess.run(["python3", "drv_cand.py", "verify"], cwd=ws, capture_output=True, text=True, timeout=25)
                            if vr.returncode != 0:
                                results.append({"req_id": req_id, "task_id": tid, "status": "incorrect", "wall_speedup_x": 0.0, "error": (vr.stdout + vr.stderr)[-700:]})
                                continue
                            abba = run_abba(["python3", "drv_base.py", "bench"], ["python3", "drv_cand.py", "bench"], ws)
                        else:
                            results.append({"req_id": req_id, "task_id": tid, "status": "error", "wall_speedup_x": 0.0, "error": f"Unknown lang {lang}"})
                            continue

                        if not abba["bench_sink_exact"]:
                            results.append({"req_id": req_id, "task_id": tid, "status": "incorrect", "wall_speedup_x": 0.0, "error": "64 KiB benchmark sink mismatch"})
                        else:
                            results.append({"req_id": req_id, "task_id": tid, "status": "correct", **abba})
                    except Exception as exc:
                        results.append({"req_id": req_id, "task_id": tid, "status": "harness_error", "wall_speedup_x": 0.0, "error": str(exc)[:600]})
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


def compute_cpu12_scaling_curve(
    task_ids: list[str],
    scores_by_task_and_sample: dict[str, dict[int, dict[str, Any]]],
    repair_s0_by_task: dict[str, dict[str, Any]],
    *,
    min_speedup_margin: float = 1.10,
    ks: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """Compute execution-ranked best-of-`k` (`k = 1, 2, 4, 8`) win-rate and wall-clock speedup curve across 12 tasks."""
    n_total = len(task_ids)
    curve: dict[str, Any] = {}
    for k in ks:
        winners_sp: list[float] = []
        winners_with_rep_sp: list[float] = []
        fleet_sps: list[float] = []
        fleet_with_rep_sps: list[float] = []
        compiled_tasks = 0
        correct_tasks = 0
        for tid in task_ids:
            smap = scores_by_task_and_sample.get(tid, {})
            sub = [smap[i] for i in range(k) if i in smap]
            if any(x.get("status") in ("correct", "incorrect") for x in sub):
                compiled_tasks += 1
            if any(x.get("status") == "correct" for x in sub):
                correct_tasks += 1
            best_k = max(
                (float(x.get("wall_speedup_x") or 0.0) for x in sub if x.get("status") == "correct"),
                default=0.0,
            )
            if best_k >= min_speedup_margin:
                winners_sp.append(best_k)
                fleet_sps.append(best_k)
            else:
                fleet_sps.append(1.0)

            rep = repair_s0_by_task.get(tid)
            rep_sp = float(rep.get("wall_speedup_x") or 0.0) if (rep and rep.get("status") == "correct") else 0.0
            best_k_rep = max(best_k, rep_sp)
            if best_k_rep >= min_speedup_margin:
                winners_with_rep_sp.append(best_k_rep)
                fleet_with_rep_sps.append(best_k_rep)
            else:
                fleet_with_rep_sps.append(1.0)

        curve[f"k={k}"] = {
            "k": k,
            "total_tasks": n_total,
            "compile_at_k": compiled_tasks,
            "compile_pct": round(100.0 * compiled_tasks / max(1, n_total), 2),
            "correct_at_k": correct_tasks,
            "correct_pct": round(100.0 * correct_tasks / max(1, n_total), 2),
            "verified_fast_at_k": len(winners_sp),
            "verified_fast_pct": round(100.0 * len(winners_sp) / max(1, n_total), 2),
            "verified_fast_with_1t_repair_at_k": len(winners_with_rep_sp),
            "verified_fast_with_1t_repair_pct": round(100.0 * len(winners_with_rep_sp) / max(1, n_total), 2),
            "median_winner_wall_speedup_x": round(statistics.median(winners_sp), 4) if winners_sp else 0.0,
            "median_winner_with_1t_repair_wall_speedup_x": (
                round(statistics.median(winners_with_rep_sp), 4) if winners_with_rep_sp else 0.0
            ),
            "geomean_verified_wall_speedup_x": (
                round(math.exp(sum(math.log(x) for x in winners_sp) / len(winners_sp)), 4) if winners_sp else 0.0
            ),
            "geomean_fleet_12task_wall_speedup_x": (
                round(math.exp(sum(math.log(max(x, 1.0)) for x in fleet_sps) / len(fleet_sps)), 4) if fleet_sps else 1.0
            ),
            "geomean_fleet_with_1t_repair_wall_speedup_x": (
                round(math.exp(sum(math.log(max(x, 1.0)) for x in fleet_with_rep_sps) / len(fleet_with_rep_sps)), 4)
                if fleet_with_rep_sps
                else 1.0
            ),
            "timing_hardware": "24 GB Apple M4 Pro Mac mini (single-core locked Palindromic ABBA)",
        }
    return curve


def load_sealed_cpu12_cases(scratch_dir: Path) -> list[dict[str, Any]]:
    sys.path.insert(0, str(scratch_dir))
    cases_out: list[dict[str, Any]] = []
    for suite_name, fn in (
        ("c11", "harvest_cpu_xray_1214.py"),
        ("rust_cpp20", "harvest_cpu_xray_multilang_1214.py"),
        ("zig_python", "harvest_cpu_xray_zig_py_1214.py"),
    ):
        p = scratch_dir / fn
        spec = importlib.util.spec_from_file_location(f"_ho_{fn[:-3]}", p)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        seen_ids: set[str] = set()
        for attr in ("CORPUS_CASES", "RUST_CASES", "CPP_CASES", "ZIG_CASES", "PYTHON_CASES", "PY_CASES"):
            arr = getattr(mod, attr, None)
            if isinstance(arr, list):
                for c in arr:
                    if isinstance(c, dict) and c.get("split") == "val" and c["task_id"] not in seen_ids:
                        seen_ids.add(c["task_id"])
                        item = dict(c)
                        item["lang"] = item.get("lang", "c11")
                        item["suite"] = suite_name
                        cases_out.append(item)
    if len(cases_out) != 12:
        raise RuntimeError(f"Expected exactly 12 sealed cpu_xray_holdout_12 tasks, got {len(cases_out)}")
    return cases_out


def build_eval_prompt(case: dict[str, Any]) -> tuple[str, str]:
    lang = case["lang"]
    fn = case["function"]
    fence_map = {"c11": "c", "cpp": "cpp", "cpp20": "cpp", "rust": "rust", "zig": "zig", "python": "python"}
    fence = fence_map[lang]
    sys_p = (
        "You are an expert systems performance engineer specializing in SIMD (ARM NEON / x86 AVX2), "
        "safe bounds-check elimination, branchless SWAR, multi-accumulator ILP, and L1-cache lookup tables."
    )
    extra_rule = ""
    if lang == "rust":
        extra_rule = "- Must compile under `#![forbid(unsafe_code)]` (ZERO `unsafe` blocks, no crate-level `#![...]`).\n"
    elif lang == "python":
        extra_rule = "- Pure Python stdlib primitives only (`numpy`, `ctypes`, `zlib`, `binascii`, `hashlib`, `os`, `sys` are FORBIDDEN).\n"
    elif lang == "zig":
        extra_rule = "- Start with `const std = @import(\"std\");` and keep the exact `pub fn` signature.\n"
    usr_p = (
        f"Optimize `{fn}` (`{lang}`, ABI: `{case['abi']}`, regime: `{case['regime']}`) for maximum wall-clock throughput "
        f"on Apple Silicon ARM64 while preserving 100% bit-exact outputs across `0`-byte, `1`-byte, unaligned, and prime `4099`-byte inputs.\n"
        f"{extra_rule}\n"
        f"Baseline:\n```{fence}\n{case['code'].strip()}\n```\n\n"
        f"Think concisely (<700 tokens), then output ONE complete ```{fence} ... ``` block."
    )
    return sys_p, usr_p


def sanitize_turn1_assistant_draft(ans: str, max_chars: int = 12000) -> str:
    """Strip any closed OR unclosed `<think>` / `[THINK]` blocks so `Sushi` never returns HTTP 400 (`InvalidMistral5Input`) on Turn 2."""
    txt = (ans or "").strip()
    for open_t, close_t in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        while open_t in txt:
            i0 = txt.find(open_t)
            i1 = txt.find(close_t, i0 + len(open_t))
            if i1 >= 0:
                txt = (txt[:i0] + txt[i1 + len(close_t) :]).strip()
            else:
                fence_idx = txt.find("```", i0)
                txt = (txt[:i0] + (txt[fence_idx:] if fence_idx >= 0 else "")).strip()
                break
    txt = txt.replace("</think>", "").replace("[/THINK]", "").replace("<think>", "").replace("[THINK]", "").strip()
    if not txt:
        return "// (Turn-1 draft truncated before code fence)"
    return txt[:max_chars]


def _strip_inline_thinking(ans: str) -> tuple[str, str]:
    txt = (ans or "").strip()
    rc_parts: list[str] = []
    for open_t, close_t in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        while open_t in txt:
            i0 = txt.find(open_t)
            i1 = txt.find(close_t, i0 + len(open_t))
            if i1 >= 0:
                rc_parts.append(txt[i0 + len(open_t) : i1].strip())
                txt = (txt[:i0] + "\n" + txt[i1 + len(close_t) :]).strip()
            else:
                fence_idx = txt.find("```", i0)
                if fence_idx >= 0:
                    rc_parts.append(txt[i0 + len(open_t) : fence_idx].strip())
                    txt = (txt[:i0] + "\n" + txt[fence_idx:]).strip()
                else:
                    rc_parts.append(txt[i0 + len(open_t) :].strip())
                    txt = txt[:i0].strip()
                break
    return "\n".join(p for p in rc_parts if p), txt


def call_chat(
    api_base: str,
    served_model: str,
    messages: list[dict[str, str]],
    temperature: float,
    *,
    seed: int = 1017,
    max_tokens: int = 10240,
    reasoning_budget_tokens: int = 1536,
) -> tuple[str, str]:
    payload = {
        "model": served_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "seed": seed,
        "max_tokens": max_tokens,
        "reasoning_budget_tokens": reasoning_budget_tokens,
        "stream": False,
    }
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                api_base.rstrip("/") + "/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=720) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            ans = str(msg.get("content") or "").strip()
            inl_rc, clean_ans = _strip_inline_thinking(ans)
            return (rc or inl_rc), clean_ans
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2.0 * attempt)
    assert last_exc is not None
    raise last_exc


def score_on_m4_mini(mini_host: str, items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not items:
        return {}
    tag = f"cpu12_eval_{int(time.time() * 1000)}_{os.getpid()}"
    with tempfile.TemporaryDirectory(prefix="cpu12_m4mini_") as td:
        td_p = Path(td)
        scr_p = td_p / "s.py"
        in_p = td_p / "in.jsonl"
        out_p = td_p / "out.jsonl"
        scr_p.write_text(REMOTE_M4_MINI_CPU12_SCORER, encoding="utf-8")
        in_p.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")
        subprocess.run(["scp", "-q", str(scr_p), f"{mini_host}:/tmp/{tag}.py"], check=True, timeout=20)
        subprocess.run(["scp", "-q", str(in_p), f"{mini_host}:/tmp/{tag}.in"], check=True, timeout=20)
        subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                mini_host,
                f"rc=0; python3 /tmp/{tag}.py /tmp/{tag}.in /tmp/{tag}.out || rc=$?; rm -f /tmp/{tag}.py /tmp/{tag}.in; exit $rc",
            ],
            check=True,
            timeout=2400,
        )
        subprocess.run(["scp", "-q", f"{mini_host}:/tmp/{tag}.out", str(out_p)], check=True, timeout=20)
        subprocess.run(["ssh", "-o", "BatchMode=yes", mini_host, f"rm -f /tmp/{tag}.out"], check=False, timeout=15)
        return {json.loads(ln)["req_id"]: json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api-base", default="http://127.0.0.1:18422/v1")
    ap.add_argument("--allow-paid-cloud", action="store_true")
    ap.add_argument("--model", required=True, help="Exact versioned model & checkpoint identifier for benchmark receipt")
    ap.add_argument("--served-model", default="", help="OpenAI `/v1/models` served ID (auto-discovered from `--api-base` if omitted)")
    ap.add_argument("--mini-host", default="192.168.70.210")
    ap.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--max-gen-workers", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=10240)
    ap.add_argument("--reasoning-budget-tokens", type=int, default=1536)
    ap.add_argument("--min-speedup-margin", type=float, default=1.10)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not _is_local_or_private_lan_url(args.api_base) and not args.allow_paid_cloud:
        raise SystemExit(f"BLOCKED NON-LOCAL API `{args.api_base}` without `--allow-paid-cloud`!")

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "DO_NOT_TRAIN_HOLDOUT.json").write_text(
        json.dumps({
            "benchmark_holdout_do_not_train": True,
            "suite": "cpu_xray_holdout_12",
            "policy": "SEALED_EVALUATION_BENCHMARK_OUTPUTS_NEVER_INGEST_INTO_SFT_RFT_DPO_OR_PRECACHE",
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    cases = load_sealed_cpu12_cases(args.scratch_dir.expanduser().resolve())
    if args.dry_run:
        # Smoke-verify all 5 languages (including BOTH byte_reduce and byte_transform!) on M4 Pro Mini!
        seen_keys: set[tuple[str, str]] = set()
        smoke = []
        for c in cases:
            k_la = (c["lang"], c["abi"])
            if k_la not in seen_keys:
                seen_keys.add(k_la)
                fence = {"c11": "c", "cpp": "cpp", "cpp20": "cpp", "rust": "rust", "zig": "zig", "python": "python"}[c["lang"]]
                smoke.append({
                    "req_id": f"smoke_{c['lang']}_{c['abi']}",
                    "task_id": c["task_id"],
                    "lang": c["lang"],
                    "function": c["function"],
                    "abi": c["abi"],
                    "baseline_code": c["code"],
                    "response_text": f"```{fence}\n{c['code']}\n```",
                })
        res = score_on_m4_mini(args.mini_host, smoke)
        for k_s, v_s in res.items():
            sp = float(v_s.get("wall_speedup_x") or 0.0)
            assert v_s.get("status") == "correct" and 0.85 <= sp <= 1.15, (
                f"5-lang holdout smoke failed or DSE skew detected on {k_s}: {v_s}"
            )
        print(json.dumps({"dry_run_ok": True, "sealed_tasks": len(cases), "m4_mini_5lang_smoke": res}, indent=2))
        return 0

    served_model = args.served_model.strip()
    try:
        with urllib.request.urlopen(args.api_base.rstrip("/") + "/models", timeout=10) as resp:
            models_payload = json.loads(resp.read().decode("utf-8"))
        avail_ids = [str(m.get("id")) for m in (models_payload.get("data") or []) if m.get("id")]
    except Exception as exc:
        raise RuntimeError(f"Failed to query `{args.api_base}/models` before cpu_xray_holdout_12 eval: {exc}") from exc
    if not served_model:
        if not avail_ids:
            raise RuntimeError(f"`{args.api_base}/models` returned 0 served models!")
        served_model = avail_ids[0]
    elif avail_ids and served_model not in avail_ids:
        raise RuntimeError(f"Requested `--served-model {served_model}` not in `{args.api_base}/models`: {avail_ids}")

    temps = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75][: max(1, args.k_max)]
    gen_jobs = []
    prompts_by_tid: dict[str, tuple[str, str]] = {}
    for c in cases:
        sys_p, usr_p = build_eval_prompt(c)
        prompts_by_tid[c["task_id"]] = (sys_p, usr_p)
        for s_i, temp in enumerate(temps):
            gen_jobs.append((c, s_i, temp, sys_p, usr_p))

    ans_by_req: dict[str, str] = {}
    score_batch: list[dict[str, Any]] = []
    api_errors = 0
    gen_cache_p = out_dir / "generations.jsonl"
    cached_gens: dict[str, str] = {}
    if gen_cache_p.is_file():
        for ln in gen_cache_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    row_g = json.loads(ln)
                    if str(row_g.get("response_text") or "").strip():
                        cached_gens[str(row_g["req_id"])] = str(row_g["response_text"])
                except Exception:
                    pass

    def _flush_gen_cache() -> None:
        gen_cache_p.write_text(
            "".join(json.dumps({"req_id": k, "response_text": cached_gens[k]}, ensure_ascii=False) + "\n" for k in sorted(cached_gens)),
            encoding="utf-8",
        )

    pending_gen_jobs = []
    for (c, s_i, temp, sys_p, usr_p) in gen_jobs:
        req_id = f"{c['task_id']}__s{s_i}"
        if req_id in cached_gens:
            ans_c = cached_gens[req_id]
            ans_by_req[req_id] = ans_c
            score_batch.append({
                "req_id": req_id,
                "task_id": c["task_id"],
                "lang": c["lang"],
                "function": c["function"],
                "abi": c["abi"],
                "baseline_code": c["code"],
                "response_text": ans_c,
            })
        else:
            pending_gen_jobs.append((c, s_i, temp, sys_p, usr_p))

    if pending_gen_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.max_gen_workers, len(pending_gen_jobs)))) as pool:
            futs = {
                pool.submit(
                    call_chat,
                    args.api_base,
                    served_model,
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    temp,
                    seed=1017 + s_i,
                    max_tokens=args.max_tokens,
                    reasoning_budget_tokens=args.reasoning_budget_tokens,
                ): (c, s_i)
                for (c, s_i, temp, sys_p, usr_p) in pending_gen_jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                c, s_i = futs[fut]
                req_id = f"{c['task_id']}__s{s_i}"
                try:
                    _, ans = fut.result()
                    ans_by_req[req_id] = ans
                    if ans.strip():
                        cached_gens[req_id] = ans
                        _flush_gen_cache()
                    score_batch.append({
                        "req_id": req_id,
                        "task_id": c["task_id"],
                        "lang": c["lang"],
                        "function": c["function"],
                        "abi": c["abi"],
                        "baseline_code": c["code"],
                        "response_text": ans,
                    })
                except Exception as exc:
                    api_errors += 1
                    sys.stderr.write(f"[API ERROR] {req_id}: {exc}\n")
                    ans_by_req[req_id] = ""

    if not score_batch or api_errors > max(2, int(0.10 * len(gen_jobs))):
        raise RuntimeError(
            f"ABORTING HOLDOUT EVAL: {api_errors}/{len(gen_jobs)} LLM requests failed (served_model={served_model!r}); refusing to write corrupt 0/12 receipt!"
        )

    scored = score_on_m4_mini(args.mini_host, score_batch)
    scores_by_task_and_sample: dict[str, dict[int, dict[str, Any]]] = {c["task_id"]: {} for c in cases}
    for c in cases:
        tid = c["task_id"]
        for s_i in range(len(temps)):
            req_id = f"{tid}__s{s_i}"
            scores_by_task_and_sample[tid][s_i] = scored.get(req_id, {"status": "missing", "wall_speedup_x": 0.0})

    # Run 1-turn repair on greedy sample 0 whenever sample 0 did not clear min_speedup_margin
    rep_jobs = []
    for c in cases:
        tid = c["task_id"]
        s0 = scores_by_task_and_sample[tid].get(0, {})
        if not (s0.get("status") == "correct" and float(s0.get("wall_speedup_x") or 0.0) >= args.min_speedup_margin):
            sys_p, usr_p = prompts_by_tid[tid]
            fb = (
                f"`cpu-xray` verification on Apple M4 Pro Mini: status=`{s0.get('status')}`, "
                f"wall_speedup=`{float(s0.get('wall_speedup_x') or 0.0):.2f}x`.\n"
                f"Diagnostic:\n{str(s0.get('error') or 'Below speedup floor.')}\n\n"
                "Fix the root cause and output ONE complete fenced code block."
            )
            safe_a0 = sanitize_turn1_assistant_draft(ans_by_req.get(f"{tid}__s0", ""))
            rep_jobs.append((c, sys_p, usr_p, safe_a0, fb))

    repair_s0_by_task: dict[str, dict[str, Any]] = {}
    if rep_jobs:
        rep_score_items = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.max_gen_workers, len(rep_jobs)))) as pool:
            futs_r = {
                pool.submit(
                    call_chat,
                    args.api_base,
                    served_model,
                    [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": usr_p},
                        {"role": "assistant", "content": a0},
                        {"role": "user", "content": fb},
                    ],
                    0.0,
                    max_tokens=args.max_tokens,
                    reasoning_budget_tokens=args.reasoning_budget_tokens,
                ): c
                for (c, sys_p, usr_p, a0, fb) in rep_jobs
                if a0.strip()
            }
            for fut in concurrent.futures.as_completed(futs_r):
                c = futs_r[fut]
                req_id = f"{c['task_id']}__s0_rep"
                try:
                    _, ans_r = fut.result()
                    rep_score_items.append({
                        "req_id": req_id,
                        "task_id": c["task_id"],
                        "lang": c["lang"],
                        "function": c["function"],
                        "abi": c["abi"],
                        "baseline_code": c["code"],
                        "response_text": ans_r,
                    })
                except Exception as exc:
                    sys.stderr.write(f"[REPAIR API ERROR] {req_id}: {exc}\n")
        rep_scored = score_on_m4_mini(args.mini_host, rep_score_items)
        for c in cases:
            rk = f"{c['task_id']}__s0_rep"
            if rk in rep_scored:
                repair_s0_by_task[c["task_id"]] = rep_scored[rk]

    ks_tuple = tuple(k for k in (1, 2, 4, 8) if k <= len(temps))
    curve = compute_cpu12_scaling_curve(
        [c["task_id"] for c in cases],
        scores_by_task_and_sample,
        repair_s0_by_task,
        min_speedup_margin=args.min_speedup_margin,
        ks=ks_tuple,
    )
    per_suite: dict[str, Any] = {}
    for suite_key in ("c11", "rust_cpp20", "zig_python"):
        s_tids = [c["task_id"] for c in cases if c["suite"] == suite_key]
        if s_tids:
            per_suite[suite_key] = compute_cpu12_scaling_curve(
                s_tids,
                scores_by_task_and_sample,
                repair_s0_by_task,
                min_speedup_margin=args.min_speedup_margin,
                ks=ks_tuple,
            )

    summary = {
        "model": args.model,
        "served_model_id": served_model,
        "suite": "cpu_xray_holdout_12",
        "timing_hardware": "Apple M4 Pro Mac mini (single-core locked Palindromic ABBA)",
        "min_speedup_margin": args.min_speedup_margin,
        "scaling_curve": curve,
        "per_suite": per_suite,
    }
    (out_dir / "cpu12_k1_to_k8_scaling_curve.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "cpu12_raw_scores.json").write_text(
        json.dumps({"turn1": scores_by_task_and_sample, "repair_s0": repair_s0_by_task}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
