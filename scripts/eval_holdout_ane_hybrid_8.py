#!/usr/bin/env python3
"""Hardware Verifier & Local `$0.00` Benchmark Evaluator for `benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl`
(plus `--selftest-all` verifying all 6 new `Metal 4.0` NAX tasks, 8 new ANE/Hybrid tasks, and 8 holdout tasks on silicon).

Executes:
  - `CoreML MIL` & `ANEForge e5rt` Python tasks on an Apple Neural Engine worker (verifying `MLComputePlan` ANE
    residency / single-island scheduling, subnormal `4e-4`, high-logit `22.0`, & `Q4_X16_SAT > 4094` spike canaries,
    genuine ANE compilation spy, zero `.mlmodelc` / `NSTemporaryDirectory` disk leaks, and warm 5-round ABBA speedup).
  - `Objective-C / C11 IOSurface` & `C11 ARM64 NEON` tasks via `clang` across narrow `S = 19`, unaligned `64B`-stride
    `S = 147` (`stride = 160`, with zeroed-C-weight anti-fallback verification), and warm `S = 384` CoreML ANE ABBA.
  - `Metal 4.0` (`-std=metal4.0`) & `Metal 3.1` / `Hybrid IOSurface Metal` kernels via native `Metal.framework` PSO reflection
    (`staticThreadgroupMemoryLength <= 32,768 B`), `0xA5`-prefilled ragged canary parity, exact per-shape dispatch-expression
    evaluation, and 5-round GPU Palindromic ABBA.

Zero paid cloud calls (`$0.00` local only), zero hardcoded LAN IPs or personal hostnames.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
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

CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def write_holdout_sentinel(out_dir: Path, suite: str = "holdout_ane_hybrid_8") -> None:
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


def extract_code_and_dispatch(answer_text: str, need_dispatch: bool) -> tuple[str, dict[str, Any]]:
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


REMOTE_ANE_PYTHON_HARNESS = r'''
import ctypes, json, math, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

def _abba_us(fn_base, fn_cand, warmup=2, inner=6, rounds=5):
    for _ in range(warmup):
        fn_base()
        fn_cand()
    b_times, c_times = [], []
    for r in range(rounds):
        order = ("B", "C", "C", "B") if (r % 2 == 0) else ("C", "B", "B", "C")
        for arm in order:
            t0 = time.perf_counter()
            if arm == "B":
                for _ in range(inner):
                    fn_base()
                b_times.append((time.perf_counter() - t0) * 1e6 / inner)
            else:
                for _ in range(inner):
                    fn_cand()
                c_times.append((time.perf_counter() - t0) * 1e6 / inner)
    med_b = float(np.median(b_times))
    med_c = float(np.median(c_times))
    return med_b, med_c, round(med_b / max(med_c, 1e-6), 4)

def _check_compute_plan_objc(mlpackage_path: str, move_compiled_to: str = "") -> dict:
    src = r"""
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <string.h>
int main(int argc, const char* argv[]) {
    @autoreleasepool {
        if (argc < 2) return 2;
        NSURL *srcURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        NSString *keepDst = (argc >= 3 && strlen(argv[2]) > 0) ? [NSString stringWithUTF8String:argv[2]] : nil;
        NSError *err = nil;
        NSURL *compiledURL = [MLModel compileModelAtURL:srcURL error:&err];
        if (!compiledURL || err) {
            printf("{\"compile_ok\":false,\"error\":\"%s\"}\n", err ? [[err localizedDescription] UTF8String] : "compile failed");
            return 0;
        }
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        __block NSDictionary *report = nil;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        if (@available(macOS 14.4, *)) {
            [MLComputePlan loadContentsOfURL:compiledURL configuration:cfg completionHandler:^(MLComputePlan *plan, NSError *pErr) {
                if (!plan || pErr) {
                    report = @{@"compile_ok": @YES, @"plan_ok": @NO};
                } else {
                    MLModelStructureProgram *prog = plan.modelStructure.program;
                    MLModelStructureProgramFunction *fn = prog.functions[@"main"];
                    double ane_w = 0.0, tot_w = 0.0;
                    int segments = 0;
                    int prev_ane = 0;
                    int total_ops = 0, ane_ops = 0;
                    for (MLModelStructureProgramOperation *op in fn.block.operations) {
                        NSString *opName = op.operatorName ?: @"";
                        if ([opName isEqualToString:@"const"]) continue;
                        total_ops++;
                        MLComputePlanDeviceUsage *u = [plan computeDeviceUsageForMLProgramOperation:op];
                        MLComputePlanCost *c = [plan estimatedCostOfMLProgramOperation:op];
                        double w = c ? c.weight : 1.0;
                        tot_w += w;
                        BOOL is_ane = [u.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]];
                        if (is_ane) {
                            ane_w += w;
                            ane_ops++;
                            if (!prev_ane) segments++;
                            prev_ane = 1;
                        } else {
                            prev_ane = 0;
                        }
                    }
                    double share = (tot_w > 0.0) ? (ane_w / tot_w) : (total_ops > 0 ? (double)ane_ops / total_ops : 1.0);
                    report = @{
                        @"compile_ok": @YES,
                        @"plan_ok": @YES,
                        @"ane_cost_share": @(share),
                        @"ane_ops": @(ane_ops),
                        @"total_ops": @(total_ops),
                        @"ane_segment_count": @(segments)
                    };
                }
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(30 * NSEC_PER_SEC)));
        } else {
            report = @{@"compile_ok": @YES, @"plan_ok": @NO};
        }

        // CRITICAL DISK HYGIENE: Move to caller's scoped TemporaryDirectory if requested, else DELETE immediately!
        NSFileManager *fm = [NSFileManager defaultManager];
        NSMutableDictionary *mut = [NSMutableDictionary dictionaryWithDictionary:(report ?: @{@"compile_ok": @NO})];
        if (keepDst) {
            NSURL *dstURL = [NSURL fileURLWithPath:keepDst];
            [fm removeItemAtURL:dstURL error:nil];
            if ([fm moveItemAtURL:compiledURL toURL:dstURL error:nil]) {
                mut[@"compiled_url"] = keepDst;
            } else {
                [fm removeItemAtURL:compiledURL error:nil];
            }
        } else {
            [fm removeItemAtURL:compiledURL error:nil];
        }
        NSData *jd = [NSJSONSerialization dataWithJSONObject:mut options:0 error:nil];
        fwrite([jd bytes], 1, [jd length], stdout);
        printf("\n");
    }
    return 0;
}
"""
    bin_p = Path(os.environ.get("TMPDIR", "/tmp")) / "_xray_mlcomputeplan_probe_v2"
    if not bin_p.is_file():
        with tempfile.NamedTemporaryFile("w", suffix=".mm", delete=False) as tf:
            tf.write(src)
            mm_p = tf.name
        try:
            subprocess.run(["clang++", "-O2", "-fobjc-arc", "-framework", "CoreML", "-framework", "Foundation", mm_p, "-o", str(bin_p)], check=True)
        finally:
            if os.path.exists(mm_p):
                os.unlink(mm_p)
    r = subprocess.run([str(bin_p), mlpackage_path, move_compiled_to], capture_output=True, text=True, timeout=60, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])

def eval_item(it: dict) -> dict:
    import coremltools as ct
    def _ct_convert(prog_obj, *, compute_units):
        return ct.convert(
            prog_obj,
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=compute_units,
            minimum_deployment_target=ct.target.macOS15,
        )
    kind = it["verify_kind"]
    b_code = it["baseline_code"]
    c_code = it["candidate_code"]
    fn_name = it["function_name"]
    rng = np.random.default_rng(20261224)

    try:
        if kind in ("trn_mil_swiglu", "ho_mil_gated_glu", "trn_mil_sram_lm", "ho_mil_sram_split", "trn_mil_safe_norm", "ho_mil_safe_norm", "ho_mil_dwsep"):
            ns_b, ns_c = {}, {}
            exec(b_code, ns_b)
            exec(c_code, ns_c)
            if fn_name not in ns_c:
                return {"status": "compile_error", "error": f"Missing function {fn_name}"}

            c_mil_nc = re.sub(r"#[^\n]*", " ", c_code)
            if kind in ("trn_mil_swiglu", "ho_mil_gated_glu", "trn_mil_sram_lm", "ho_mil_sram_split", "ho_mil_dwsep") and "mb.linear" in c_mil_nc:
                return {"status": "incorrect", "error": "LINEAR_NOT_CONV1X1: candidate kept channel-last mb.linear instead of native [1, C, 1, S] mb.conv"}

            if kind in ("trn_mil_swiglu", "ho_mil_gated_glu"):
                d_in, h_ff, seq = 1024, 3072, (256 if kind == "trn_mil_swiglu" else 192)
                w1 = (rng.standard_normal((h_ff, d_in)) * 0.03).astype(np.float16)
                w2 = (rng.standard_normal((h_ff, d_in)) * 0.03).astype(np.float16)
                w3 = (rng.standard_normal((d_in, h_ff)) * 0.03).astype(np.float16)
                pb = ns_b[fn_name](w1, w2, w3, seq)
                pc = ns_c[fn_name](w1, w2, w3, seq)
                x_test = (rng.standard_normal((1, seq, d_in)) * 0.5).astype(np.float16)
                in_key = "x" if kind == "trn_mil_swiglu" else "inp"
                out_key = "y" if kind == "trn_mil_swiglu" else "out"
                mb_cpu = _ct_convert(pb, compute_units=ct.ComputeUnit.CPU_ONLY)
                ref = mb_cpu.predict({in_key: x_test.astype(np.float32)})[out_key]
            elif kind in ("trn_mil_sram_lm", "ho_mil_sram_split"):
                d_in, v_out, seq = 768, (36864 if kind == "trn_mil_sram_lm" else 24576), 128
                wv = (rng.standard_normal((v_out, d_in)) * 0.03).astype(np.float16)
                if kind == "trn_mil_sram_lm":
                    pb = ns_b[fn_name](wv, seq)
                    pc = ns_c[fn_name](wv, seq)
                    x_test = (rng.standard_normal((1, d_in, 1, seq)) * 0.5).astype(np.float16)
                    in_key, out_key = "x", "logits"
                else:
                    bv = (rng.standard_normal(v_out) * 0.02).astype(np.float16)
                    pb = ns_b[fn_name](wv, bv, 0.5, seq)
                    pc = ns_c[fn_name](wv, bv, 0.5, seq)
                    x_test = (rng.standard_normal((1, seq, d_in)) * 0.5).astype(np.float16)
                    in_key, out_key = "feat", "scores"
                if "concat" not in c_mil_nc and c_mil_nc.count("conv(") < 2:
                    return {"status": "incorrect", "error": "ANE_SRAM_TILE_SPILL_RISK: C_out > 16384 not split into SRAM-sized chunks"}
                mb_cpu = _ct_convert(pb, compute_units=ct.ComputeUnit.CPU_ONLY)
                ref = mb_cpu.predict({in_key: x_test.astype(np.float32)})[out_key]
            elif kind in ("trn_mil_safe_norm", "ho_mil_safe_norm"):
                c_dim, seq = 2048, 256
                gn = (np.ones(c_dim) + rng.standard_normal(c_dim) * 0.05).astype(np.float16)
                wc = (rng.standard_normal((c_dim, c_dim)) * 0.06).astype(np.float16)
                in_key = "x" if kind == "trn_mil_safe_norm" else "inp"
                out_key = "out" if kind == "trn_mil_safe_norm" else "y_safe"
                x_test = (rng.standard_normal((1, c_dim, 1, seq)) * 4e-4).astype(np.float16)
                x_test[:, :, :, :8] = (rng.uniform(8.0, 14.0, size=(1, c_dim, 1, 8))).astype(np.float16)
                wc_big = (np.eye(c_dim, dtype=np.float32) * 20.0 + wc.astype(np.float32)).astype(np.float16)
                pc = ns_c[fn_name](gn, wc_big, seq)
                pb = ns_b[fn_name](gn, wc_big, seq)
                mb_cpu = _ct_convert(pb, compute_units=ct.ComputeUnit.CPU_ONLY)
                xf = x_test.astype(np.float64)
                if kind == "trn_mil_safe_norm":
                    denom = np.sqrt(np.mean(xf * xf, axis=1, keepdims=True) + 1e-12)
                    nrm = np.where(np.max(np.abs(xf), axis=1, keepdims=True) == 0.0, 0.0, (xf / denom)) * gn.astype(np.float64).reshape(1, c_dim, 1, 1)
                    zf = np.einsum("oc,bcis->bois", wc_big.astype(np.float64), nrm)
                    ref = np.where(zf > 20.0, zf, np.log1p(np.exp(np.minimum(zf, 20.0)))).astype(np.float32)
                else:
                    denom = np.sqrt(np.sum(xf * xf, axis=1, keepdims=True) + 1e-12)
                    nrm = np.where(np.max(np.abs(xf), axis=1, keepdims=True) == 0.0, 0.0, (xf / denom)) * gn.astype(np.float64).reshape(1, c_dim, 1, 1)
                    zf = np.einsum("oc,bcis->bois", wc_big.astype(np.float64), nrm)
                    zm = np.max(zf, axis=1, keepdims=True)
                    ref = (zm + np.log(np.sum(np.exp(zf - zm), axis=1, keepdims=True))).astype(np.float32)
            elif kind == "ho_mil_dwsep":
                c_in, c_out, h_sz, w_sz = 256, 1024, 48, 48
                wd = (rng.standard_normal((c_in, 1, 3, 3)) * 0.05).astype(np.float16)
                wp = (rng.standard_normal((c_out, c_in)) * 0.04).astype(np.float16)
                pb = ns_b[fn_name](wd, wp, h_sz, w_sz)
                pc = ns_c[fn_name](wd, wp, h_sz, w_sz)
                x_test = (rng.standard_normal((1, h_sz, w_sz, c_in)) * 0.5).astype(np.float16)
                in_key, out_key = "img_nhwc", "feat_bchw"
                mb_cpu = _ct_convert(pb, compute_units=ct.ComputeUnit.CPU_ONLY)
                ref = mb_cpu.predict({in_key: x_test.astype(np.float32)})[out_key]

            # Convert with CPU_ONLY first (`0` root-owned `aned` cache growth!), compile to ONE fixed canonical `.mlmodelc`
            # slot path (`/tmp/_xray_ane_fixed_slot/cand.mlmodelc`), check MLComputePlan, and benchmark ANE vs CPU_ONLY baseline!
            fixed_slot = Path("/tmp/_xray_ane_fixed_slot")
            fixed_slot.mkdir(parents=True, exist_ok=True)
            cand_pkg = str(fixed_slot / "cand.mlpackage")
            cand_mlc = str(fixed_slot / "cand.mlmodelc")
            shutil.rmtree(cand_pkg, ignore_errors=True)
            mc_pkg_only = _ct_convert(pc, compute_units=ct.ComputeUnit.CPU_ONLY)
            mc_pkg_only.save(cand_pkg)
            plan_info = _check_compute_plan_objc(cand_pkg, cand_mlc)
            shutil.rmtree(cand_pkg, ignore_errors=True)
            if not plan_info.get("compile_ok"):
                return {"status": "compile_error", "error": str(plan_info)}
            if not plan_info.get("plan_ok"):
                return {"status": "incorrect", "error": f"MLComputePlan failed closed: {plan_info}"}
            min_ane_share = 0.40 if (kind in ("trn_mil_sram_lm", "ho_mil_sram_split") and int(plan_info.get("ane_ops", 0)) >= 3) else 0.70
            if float(plan_info.get("ane_cost_share", 0.0)) < min_ane_share:
                return {"status": "incorrect", "error": f"Low ANE residency (<{min_ane_share:.2f}): {plan_info}"}
            if int(plan_info.get("ane_segment_count", 1)) > 1:
                return {"status": "incorrect", "error": f"ANE graph fragmented across {plan_info['ane_segment_count']} segments!"}

            mc_ane = ct.models.CompiledMLModel(cand_mlc, compute_units=ct.ComputeUnit.CPU_AND_NE)
            pred_d = mc_ane.predict({in_key: x_test.astype(np.float32)})
            if out_key in pred_d:
                got = pred_d[out_key]
            else:
                ordered_vals = [
                    v for _, v in sorted(
                        pred_d.items(),
                        key=lambda kv: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", kv[0])],
                    )
                ]
                if len(ordered_vals) >= 2 and all(v.ndim == 4 for v in ordered_vals) and ref.ndim == 3:
                    got4 = np.concatenate(ordered_vals, axis=1)
                    got = np.transpose(np.squeeze(got4, axis=2), (0, 2, 1))
                else:
                    got = np.concatenate(ordered_vals, axis=(-1 if ref.ndim == 3 else 1))
            if not np.all(np.isfinite(got)):
                shutil.rmtree(cand_mlc, ignore_errors=True)
                return {"status": "incorrect", "error": "Non-finite NaN/Inf output on ANE canary!"}
            max_err = float(np.max(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
            tol = 0.25 if "safe_norm" in kind else 0.08
            if max_err > tol:
                shutil.rmtree(cand_mlc, ignore_errors=True)
                return {"status": "incorrect", "error": f"max_abs_err={max_err:.5f} > tol={tol}"}

            inp_dict = {in_key: x_test.astype(np.float32)}
            b_us, c_us, sp = _abba_us(lambda: mb_cpu.predict(inp_dict), lambda: mc_ane.predict(inp_dict), warmup=3, inner=6, rounds=5)
            shutil.rmtree(cand_mlc, ignore_errors=True)
            return {"status": "correct", "speedup": sp, "baseline_us": round(b_us, 2), "candidate_us": round(c_us, 2), "max_abs_err": round(max_err, 6), "plan": plan_info}

        elif kind in ("trn_py_aneforge_mlp", "ho_py_ane_ffn"):
            # Static + dynamic check against pure-NumPy host bypasses: candidate MUST execute ANE (`aneforge` or `coremltools`) on S >= 64!
            c_nocomment = re.sub(r"#[^\n]*", " ", c_code)
            if not (("aneforge" in c_nocomment or "coremltools" in c_nocomment) and ("conv1x1" in c_nocomment or "conv(" in c_nocomment)):
                return {"status": "incorrect", "error": "Candidate bypassed ANE 1x1 Conv offload (pure-host NumPy bypass rejected)"}

            ane_compiles = [0]
            orig_ct_convert = ct.convert
            def _spy_ct_convert(*a, **kw):
                cu = kw.get("compute_units")
                if cu in (None, ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_AND_NE):
                    ane_compiles[0] += 1
                if kw.get("convert_to") == "mlprogram":
                    kw.setdefault("minimum_deployment_target", ct.target.macOS15)
                return orig_ct_convert(*a, **kw)
            ct.convert = _spy_ct_convert
            orig_af_compile = None
            try:
                import aneforge as _af_mod
                orig_af_compile = _af_mod.compile
                def _spy_af_compile(*a, **kw):
                    ane_compiles[0] += 1
                    return orig_af_compile(*a, **kw)
                _af_mod.compile = _spy_af_compile
            except Exception:
                _af_mod = None

            try:
                ns_b, ns_c = {}, {}
                exec(b_code, ns_b)
                exec(c_code, ns_c)
                if fn_name not in ns_c:
                    return {"status": "compile_error", "error": f"Missing {fn_name}"}

                # Canary 1: narrow S=3 + Canary 2: S=128 with genuine >4094.0 aligned dot-product spike testing Q4_X16_SAT = 4094.0!
                d_can, h_can = 384, 1152
                w1_c = (rng.standard_normal((h_can, d_can)) * 0.06).astype(np.float32)
                w1_c[0, :] = np.abs(w1_c[0, :]) + 0.35  # aligned positive row -> dot product > 9,000 > Q4_X16_SAT = 4094.0!
                w2_c = (rng.standard_normal((h_can, d_can)) * 0.06).astype(np.float32)
                w2_c[0, :] = np.abs(w2_c[0, :]) + 0.25
                wd_c = (rng.standard_normal((d_can, h_can)) * 0.06).astype(np.float32)

                for s_len in (3, 128):
                    x_in = (rng.standard_normal((1, s_len, d_can)) * (1.0 if s_len == 3 else 4.0)).astype(np.float32)
                    if s_len == 128:
                        x_in[0, 0, :] = 64.0  # dot(x_in[0,0], w1_c[0]) >= 64 * 384 * 0.35 = 8,601.6 > 4,094.0!
                    args_c = (x_in, w1_c, wd_c) if kind == "trn_py_aneforge_mlp" else (x_in, w1_c, w2_c, wd_c)
                    ref = ns_b[fn_name](*args_c)
                    got = ns_c[fn_name](*args_c)
                    if not np.all(np.isfinite(got)):
                        return {"status": "incorrect", "error": f"Non-finite NaN/Inf on S={s_len} Q4_X16_SAT=4094.0 spike canary!"}
                    rel_err = float(np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1.0))
                    if rel_err > 0.04:
                        return {"status": "incorrect", "error": f"S={s_len} rel_err={rel_err:.4f} > 0.04"}

                if ane_compiles[0] < 1:
                    return {"status": "incorrect", "error": "Candidate did not compile/execute any ANE program on S=128!"}

                # Warm steady-state benchmark at production batched encoder size [1, 256, 768] -> 3072 -> 768 (~1.2-1.8 GFLOP)
                d_b, h_b, s_b = 768, 3072, 256
                w1_b = (rng.standard_normal((h_b, d_b)) * 0.04).astype(np.float32)
                w2_b = (rng.standard_normal((h_b, d_b)) * 0.04).astype(np.float32)
                wd_b = (rng.standard_normal((d_b, h_b)) * 0.04).astype(np.float32)
                x_bench = (rng.standard_normal((1, s_b, d_b)) * 0.5).astype(np.float32)
                b_args = (x_bench, w1_b, wd_b) if kind == "trn_py_aneforge_mlp" else (x_bench, w1_b, w2_b, wd_b)
                b_us, c_us, sp = _abba_us(lambda: ns_b[fn_name](*b_args), lambda: ns_c[fn_name](*b_args), warmup=2, inner=4, rounds=5)
                return {"status": "correct", "speedup": sp, "baseline_us": round(b_us, 2), "candidate_us": round(c_us, 2), "ane_compiles_observed": ane_compiles[0]}
            finally:
                ct.convert = orig_ct_convert
                if _af_mod is not None and orig_af_compile is not None:
                    _af_mod.compile = orig_af_compile

        elif kind in ("trn_c_audio_stem", "ho_c_spectral_stem", "trn_c_narrow_i8"):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                is_objc = ("CVPixelBuffer" in c_code and "MLModel" in c_code) or ("#import" in c_code and "CoreML" in c_code)
                if kind in ("trn_c_audio_stem", "ho_c_spectral_stem") and not is_objc:
                    return {"status": "incorrect", "error": "Candidate omitted Objective-C CVPixelBuffer + MLModel zero-copy IOSurface ANE path"}
                b_src = td_p / "base.c"
                c_src = td_p / ("cand.m" if is_objc else "cand.c")
                b_so = td_p / "libbase.dylib"
                c_so = td_p / "libcand.dylib"
                b_src.write_text(b_code)
                c_src.write_text(c_code)
                subprocess.run(["clang", "-O3", "-DACCELERATE_NEW_LAPACK=1", "-Wno-deprecated-declarations", "-dynamiclib", str(b_src), "-o", str(b_so)], check=True, capture_output=True, text=True)
                c_flags = ["clang", "-O3", "-DACCELERATE_NEW_LAPACK=1", "-Wno-deprecated-declarations", "-dynamiclib"]
                if is_objc:
                    c_flags += ["-fobjc-arc", "-framework", "Foundation", "-framework", "CoreML", "-framework", "CoreVideo", "-framework", "IOSurface", "-framework", "Accelerate"]
                else:
                    c_flags += ["-framework", "Accelerate"]
                rc = subprocess.run([*c_flags, str(c_src), "-o", str(c_so)], capture_output=True, text=True)
                if rc.returncode != 0:
                    return {"status": "compile_error", "error": rc.stderr[:900]}

                lb = ctypes.CDLL(str(b_so))
                lc = ctypes.CDLL(str(c_so))
                fb = getattr(lb, fn_name)
                fc = getattr(lc, fn_name)

                if kind == "trn_c_narrow_i8":
                    for s_r, n_c, k_d in ((2, 67, 128), (3, 512, 512)):
                        ng = k_d // 64
                        x = rng.standard_normal((s_r, k_d)).astype(np.float32)
                        w = rng.integers(-127, 127, size=(n_c, k_d), dtype=np.int8)
                        sc = (rng.uniform(0.01, 0.05, size=(n_c, ng))).astype(np.float32)
                        yb = np.full((s_r, n_c), -999.0, dtype=np.float32)
                        yc = np.full((s_r, n_c), -777.0, dtype=np.float32)
                        sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
                        fb.argtypes = fc.argtypes = sig
                        fb(x.ctypes.data, w.ctypes.data, sc.ctypes.data, yb.ctypes.data, s_r, n_c, k_d)
                        fc(x.ctypes.data, w.ctypes.data, sc.ctypes.data, yc.ctypes.data, s_r, n_c, k_d)
                        if float(np.max(np.abs(yb - yc))) > 1e-3:
                            return {"status": "incorrect", "error": f"mismatch max_err={np.max(np.abs(yb - yc))}"}
                    b_us, c_us, sp = _abba_us(
                        lambda: fb(x.ctypes.data, w.ctypes.data, sc.ctypes.data, yb.ctypes.data, 3, 512, 512),
                        lambda: fc(x.ctypes.data, w.ctypes.data, sc.ctypes.data, yc.ctypes.data, 3, 512, 512),
                        warmup=3, inner=10, rounds=5,
                    )
                    return {"status": "correct", "speedup": sp, "baseline_us": round(b_us, 2), "candidate_us": round(c_us, 2)}

                # Audio / spectral Conv1D stem:
                #   1. S=19 (< 32): standalone AMX fallback parity,
                #   2. S=147 (>= 32, 147 % 32 == 19 != 0 -> IOSurface stride=160 != 147!): real `.mlmodelc` CoreML ANE IOSurface
                #      parity WITH zeroed dummy C weight pointers so any silent fallback to CPU `cblas_sgemm` fails immediately!
                #   3. S=384 (C_in=128, C_mid=384, C_out=256): warm `.mlmodelc` CoreML ANE IOSurface Palindromic ABBA timing!
                from coremltools.converters.mil import Builder as mb
                sig = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
                fb.argtypes = fc.argtypes = sig
                env_key = "XRAY_STEM_MLMODELC" if kind == "trn_c_audio_stem" else "XRAY_SPECTRAL_MLMODELC"

                def _compile_stem_mlmodelc(cin_v: int, cmid_v: int, cout_v: int, sf_v: int, wk3_arr: np.ndarray, wpw_arr: np.ndarray, tag_s: str) -> str:
                    wk4 = wk3_arr.astype(np.float16).reshape(cmid_v, cin_v, 1, 3)
                    wp4 = wpw_arr.astype(np.float16).reshape(cout_v, cmid_v, 1, 1)
                    @mb.program(input_specs=[mb.TensorSpec(shape=(1, cin_v, 1, sf_v), dtype=ct.converters.mil.mil.types.fp16)], opset_version=ct.target.macOS15)
                    def stem_p(x):
                        c1 = mb.conv(x=x, weight=wk4, pad_type="same")
                        if kind == "trn_c_audio_stem":
                            act = mb.gelu(x=c1, mode="TANH_APPROXIMATION")
                        else:
                            act = mb.silu(x=c1)
                        return mb.conv(x=act, weight=wp4, pad_type="valid", name="y")
                    mlm = ct.convert(
                        stem_p,
                        convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16,
                        compute_units=ct.ComputeUnit.CPU_ONLY,
                        minimum_deployment_target=ct.target.macOS15,
                        inputs=[ct.TensorType(name="x", dtype=np.float16)],
                        outputs=[ct.TensorType(name="y", dtype=np.float16)],
                    )
                    fixed_slot = Path("/tmp/_xray_ane_fixed_slot")
                    fixed_slot.mkdir(parents=True, exist_ok=True)
                    pkg = fixed_slot / f"stem_{tag_s}.mlpackage"
                    dst_mlc = fixed_slot / f"stem_{tag_s}.mlmodelc"
                    shutil.rmtree(pkg, ignore_errors=True)
                    mlm.save(str(pkg))
                    pinfo = _check_compute_plan_objc(str(pkg), str(dst_mlc))
                    shutil.rmtree(pkg, ignore_errors=True)
                    if not pinfo.get("compiled_url"):
                        raise RuntimeError(f"Failed to compile stem .mlmodelc: {pinfo}")
                    return str(pinfo["compiled_url"])

                try:
                    c_in, c_mid, c_out = 64, 128, 128
                    wk3 = (rng.standard_normal((c_mid, c_in, 3)) * 0.06).astype(np.float32)
                    wpw = (rng.standard_normal((c_out, c_mid)) * 0.06).astype(np.float32)
                    wk3_zero = np.zeros_like(wk3)
                    wpw_zero = np.zeros_like(wpw)

                    # Case 1: S=19 (< 32) standalone AMX fallback
                    os.environ.pop(env_key, None)
                    x19 = (rng.standard_normal((c_in, 19)) * 0.5).astype(np.float32)
                    yb19 = np.full((c_out, 19), -111.0, dtype=np.float32)
                    yc19 = np.full((c_out, 19), -222.0, dtype=np.float32)
                    fb(x19.ctypes.data, wk3.ctypes.data, wpw.ctypes.data, yb19.ctypes.data, c_in, c_mid, c_out, 19)
                    fc(x19.ctypes.data, wk3.ctypes.data, wpw.ctypes.data, yc19.ctypes.data, c_in, c_mid, c_out, 19)
                    err19 = float(np.max(np.abs(yb19 - yc19)))
                    if not np.all(np.isfinite(yc19)) or err19 > 0.06:
                        return {"status": "incorrect", "error": f"S=19 fallback max_err={err19:.5f}"}

                    # Case 2: S=147 (>= 32, unaligned 64B IOSurface stride=160 != 147) + zeroed C weights anti-fallback check!
                    mlc_147 = _compile_stem_mlmodelc(c_in, c_mid, c_out, 147, wk3, wpw, "147")
                    os.environ[env_key] = mlc_147
                    x147 = (rng.standard_normal((c_in, 147)) * 0.5).astype(np.float32)
                    yb147 = np.full((c_out, 147), -111.0, dtype=np.float32)
                    yc147 = np.full((c_out, 147), -222.0, dtype=np.float32)
                    fb(x147.ctypes.data, wk3.ctypes.data, wpw.ctypes.data, yb147.ctypes.data, c_in, c_mid, c_out, 147)
                    fc(x147.ctypes.data, wk3_zero.ctypes.data, wpw_zero.ctypes.data, yc147.ctypes.data, c_in, c_mid, c_out, 147)
                    err147 = float(np.max(np.abs(yb147 - yc147)))
                    mean147 = float(np.mean(np.abs(yb147 - yc147)))
                    bad_idx = tuple(int(v) for v in np.unravel_index(int(np.argmax(np.abs(yb147 - yc147))), yb147.shape))
                    if not np.all(np.isfinite(yc147)) or err147 > 0.06:
                        return {"status": "incorrect", "error": f"S=147 (64B IOSurface stride=160 / ANE execution) max_err={err147:.5f} mean_err={mean147:.5f} at={bad_idx} ref={yb147[bad_idx]:.4f} got={yc147[bad_idx]:.4f}"}

                    # Case 3: Warm ANE IOSurface Palindromic ABBA benchmark at C_in=128, C_mid=384, C_out=256, S=384
                    cb_in, cb_mid, cb_out, sb_f = 128, 384, 256, 384
                    wk3_b = (rng.standard_normal((cb_mid, cb_in, 3)) * 0.05).astype(np.float32)
                    wpw_b = (rng.standard_normal((cb_out, cb_mid)) * 0.05).astype(np.float32)
                    mlc_384 = _compile_stem_mlmodelc(cb_in, cb_mid, cb_out, sb_f, wk3_b, wpw_b, "384")
                    os.environ[env_key] = mlc_384
                    x_b = (rng.standard_normal((cb_in, sb_f)) * 0.5).astype(np.float32)
                    yb = np.zeros((cb_out, sb_f), dtype=np.float32)
                    yc = np.zeros((cb_out, sb_f), dtype=np.float32)
                    b_us, c_us, sp = _abba_us(
                        lambda: fb(x_b.ctypes.data, wk3_b.ctypes.data, wpw_b.ctypes.data, yb.ctypes.data, cb_in, cb_mid, cb_out, sb_f),
                        lambda: fc(x_b.ctypes.data, wk3_b.ctypes.data, wpw_b.ctypes.data, yc.ctypes.data, cb_in, cb_mid, cb_out, sb_f),
                        warmup=2, inner=4, rounds=5,
                    )
                    return {"status": "correct", "speedup": sp, "baseline_us": round(b_us, 2), "candidate_us": round(c_us, 2)}
                finally:
                    os.environ.pop(env_key, None)

        return {"status": "error", "error": f"Unhandled Python/C kind {kind}"}
    except Exception as exc:
        return {"status": "compile_error", "error": f"{type(exc).__name__}: {exc}"}

if len(sys.argv) >= 3 and sys.argv[2] == "--single":
    item = json.loads(Path(sys.argv[1]).read_text())
    res = eval_item(item)
    res["task_id"] = item["task_id"]
    res["sample_idx"] = item.get("sample_idx", 0)
    print(json.dumps(res))
    raise SystemExit(0)

import fcntl
_ane_lock_f = open("/tmp/_xray_ane_eval_host.lock", "a+", encoding="utf-8")
fcntl.flock(_ane_lock_f.fileno(), fcntl.LOCK_EX)
try:
    payload = json.loads(Path(sys.argv[1]).read_text())
    out = []
    for idx, item in enumerate(payload["items"]):
        with tempfile.NamedTemporaryFile("w", suffix=f"_it{idx}.json", delete=False) as tf:
            tf.write(json.dumps(item))
            item_p = tf.name
        try:
            cp = subprocess.run(
                [sys.executable, sys.argv[0], item_p, "--single"],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if cp.returncode == 0 and cp.stdout.strip():
                res = json.loads(cp.stdout.strip().splitlines()[-1])
            else:
                res = {
                    "status": "incorrect",
                    "error": f"candidate_crash rc={cp.returncode}: {(cp.stderr or cp.stdout)[-300:]}",
                    "task_id": item["task_id"],
                    "sample_idx": item.get("sample_idx", 0),
                }
        except subprocess.TimeoutExpired:
            res = {
                "status": "incorrect",
                "error": "candidate_timeout_180s",
                "task_id": item["task_id"],
                "sample_idx": item.get("sample_idx", 0),
            }
        except Exception as exc:
            res = {
                "status": "incorrect",
                "error": f"harness_child_exc: {type(exc).__name__}: {exc}",
                "task_id": item["task_id"],
                "sample_idx": item.get("sample_idx", 0),
            }
        finally:
            try:
                os.unlink(item_p)
            except OSError:
                pass
        out.append(res)
    print(json.dumps(out))
finally:
    fcntl.flock(_ane_lock_f.fileno(), fcntl.LOCK_UN)
    _ane_lock_f.close()
'''


REMOTE_METAL_HARNESS_OBJC = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static id<MTLComputePipelineState> compile_pso(id<MTLDevice> dev, NSString *src, NSString *fnName, bool m40, NSString **errOut, NSUInteger *tgBytesOut) {
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (m40) {
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
        }
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        *errOut = err ? [err localizedDescription] : @"newLibraryWithSource failed";
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) {
        *errOut = [NSString stringWithFormat:@"Missing kernel function %@", fnName];
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        *errOut = err ? [err localizedDescription] : @"newComputePipelineStateWithFunction failed";
        return nil;
    }
    *tgBytesOut = pso.staticThreadgroupMemoryLength;
    if (pso.staticThreadgroupMemoryLength > 32768) {
        *errOut = [NSString stringWithFormat:@"staticThreadgroupMemoryLength (%lu) > 32768", (unsigned long)pso.staticThreadgroupMemoryLength];
        return nil;
    }
    return pso;
}

static double time_pso_us(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso, const std::vector<id<MTLBuffer>> &bufs, MTLSize grid, MTLSize tg, int inner) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    for (size_t i = 0; i < bufs.size(); ++i) [enc setBuffer:bufs[i] offset:0 atIndex:i];
    for (int it = 0; it < inner; ++it) [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    double gpu_s = cb.GPUEndTime - cb.GPUStartTime;
    return (gpu_s * 1e6) / (double)inner;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 2) return 2;
        NSData *inData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]];
        NSDictionary *spec = [NSJSONSerialization JSONObjectWithData:inData options:0 error:nil];
        NSString *kind = spec[@"verify_kind"];
        NSString *fnName = spec[@"function_name"];
        NSString *baseSrc = spec[@"baseline_code"];
        NSString *candSrc = spec[@"candidate_code"];
        bool isM40 = [spec[@"metal_std"] isEqualToString:@"metal4.0"];
        NSArray *candThreads = spec[@"cand_threads"];
        NSArray *candGridScale = spec[@"cand_grid_div"];
        NSArray *candGrids = spec[@"cand_grids"];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSString *errB = nil, *errC = nil;
        NSUInteger tgB = 0, tgC = 0;
        id<MTLComputePipelineState> psoB = compile_pso(dev, baseSrc, fnName, false, &errB, &tgB);
        if (!psoB) {
            printf("{\"status\":\"infra_error\",\"error\":\"baseline compile failed: %s\"}\n", [errB UTF8String]);
            return 0;
        }
        id<MTLComputePipelineState> psoC = compile_pso(dev, candSrc, fnName, isM40, &errC, &tgC);
        if (!psoC) {
            NSString *clean = [[errC componentsSeparatedByCharactersInSet:[NSCharacterSet newlineCharacterSet]] componentsJoinedByString:@" | "];
            if ([clean length] > 800) clean = [clean substringToIndex:800];
            printf("{\"status\":\"compile_error\",\"error\":\"%s\"}\n", [[clean stringByReplacingOccurrencesOfString:@"\"" withString:@"'"] UTF8String]);
            return 0;
        }

        uint32_t tx = [candThreads[0] unsignedIntValue];
        uint32_t ty = [candThreads[1] unsignedIntValue];
        uint32_t tz = [candThreads[2] unsignedIntValue];
        if (tx == 0 || ty == 0 || tz == 0 || tx * ty * tz > psoC.maxTotalThreadsPerThreadgroup) {
            printf("{\"status\":\"incorrect\",\"error\":\"threads %u > pso max %lu\"}\n", tx*ty*tz, (unsigned long)psoC.maxTotalThreadsPerThreadgroup);
            return 0;
        }

        auto ceil_div = [](uint32_t a, uint32_t b) { return (a + b - 1u) / std::max(b, 1u); };
        uint32_t dx = candGridScale ? [candGridScale[0] unsignedIntValue] : tx;
        uint32_t dy = candGridScale ? [candGridScale[1] unsignedIntValue] : ty;
        auto pick_cand_grid = [&](int idx, MTLSize fallback) -> MTLSize {
            if (candGrids && (NSUInteger)idx < [candGrids count]) {
                NSArray *g = candGrids[(NSUInteger)idx];
                if ([g count] >= 3) {
                    return MTLSizeMake(
                        std::max(1u, [g[0] unsignedIntValue]),
                        std::max(1u, [g[1] unsignedIntValue]),
                        std::max(1u, [g[2] unsignedIntValue])
                    );
                }
            }
            return fallback;
        };

        double max_err_seen = 0.0;
        std::vector<id<MTLBuffer>> benchBufsB, benchBufsC;
        MTLSize benchGridB, benchTgB, benchGridC, benchTgC;
        int benchInner = 8;

        if ([kind isEqualToString:@"q4sub64_gateup"]) {
            struct Q4Sub64 { _Float16 ds; _Float16 db; uint8_t qs[32]; };
            uint32_t shapes[2][3] = {{19, 37, 128}, {256, 512, 1024}};
            for (int si = 0; si < 2; ++si) {
                uint32_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2], nb = K / 64;
                id<MTLBuffer> bX = [dev newBufferWithLength:M*K*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bWg = [dev newBufferWithLength:N*nb*sizeof(Q4Sub64) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bWu = [dev newBufferWithLength:N*nb*sizeof(Q4Sub64) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOb = [dev newBufferWithLength:M*N*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOc = [dev newBufferWithLength:M*N*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bD = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                uint16_t *px = (uint16_t*)bX.contents;
                for (size_t i = 0; i < (size_t)M*K; ++i) px[i] = f32_to_bf16(0.25f * sinf((float)i * 0.13f));
                Q4Sub64 *pwg = (Q4Sub64*)bWg.contents, *pwu = (Q4Sub64*)bWu.contents;
                for (size_t i = 0; i < (size_t)N*nb; ++i) {
                    pwg[i].ds = (_Float16)0.02f; pwg[i].db = (_Float16)(-0.15f);
                    pwu[i].ds = (_Float16)0.025f; pwu[i].db = (_Float16)(-0.18f);
                    for (int j = 0; j < 32; ++j) { pwg[i].qs[j] = (uint8_t)((i + j*7) & 0xFF); pwu[i].qs[j] = (uint8_t)((i*3 + j*5) & 0xFF); }
                }
                memset(bOb.contents, 0xA5, M*N*2); memset(bOc.contents, 0xA5, M*N*2);
                uint32_t *pd = (uint32_t*)bD.contents; pd[0] = M; pd[1] = N; pd[2] = K;
                MTLSize tg0 = MTLSizeMake(16, 16, 1), gr0 = MTLSizeMake(ceil_div(N, 16), ceil_div(M, 16), 1);
                MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(si, MTLSizeMake(ceil_div(N, dx), ceil_div(M, dy), 1));
                time_pso_us(q, psoB, {bX, bWg, bWu, bOb, bD}, gr0, tg0, 1);
                time_pso_us(q, psoC, {bX, bWg, bWu, bOc, bD}, grc, tgc, 1);
                uint16_t *ob = (uint16_t*)bOb.contents, *oc = (uint16_t*)bOc.contents;
                for (size_t i = 0; i < (size_t)M*N; ++i) {
                    double e = std::fabs((double)bf16_to_f32(ob[i]) - (double)bf16_to_f32(oc[i]));
                    max_err_seen = std::max(max_err_seen, e);
                }
                if (max_err_seen > 0.08 || std::isnan(max_err_seen)) {
                    printf("{\"status\":\"incorrect\",\"error\":\"max_err=%.5f\"}\n", max_err_seen); return 0;
                }
                if (si == 1) { benchBufsB = {bX, bWg, bWu, bOb, bD}; benchBufsC = {bX, bWg, bWu, bOc, bD}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc; }
            }
        } else if ([kind isEqualToString:@"bf16_win_attn_d256"]) {
            uint32_t shapes[2][4] = {{19, 19, 2, 13}, {128, 128, 8, 64}};
            for (int si = 0; si < 2; ++si) {
                uint32_t Sq = shapes[si][0], Sk = shapes[si][1], H = shapes[si][2], win = shapes[si][3], D = 256;
                id<MTLBuffer> bQ = [dev newBufferWithLength:H*Sq*D*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bK = [dev newBufferWithLength:H*Sk*D*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bV = [dev newBufferWithLength:H*Sk*D*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOb = [dev newBufferWithLength:H*Sq*D*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOc = [dev newBufferWithLength:H*Sq*D*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bP = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSc = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
                for (size_t i = 0; i < (size_t)H*Sq*D; ++i) ((uint16_t*)bQ.contents)[i] = f32_to_bf16(0.2f * cosf((float)i * 0.07f));
                for (size_t i = 0; i < (size_t)H*Sk*D; ++i) {
                    ((uint16_t*)bK.contents)[i] = f32_to_bf16(0.2f * sinf((float)i * 0.11f));
                    ((uint16_t*)bV.contents)[i] = f32_to_bf16(0.2f * cosf((float)i * 0.05f));
                }
                memset(bOb.contents, 0xA5, H*Sq*D*2); memset(bOc.contents, 0xA5, H*Sq*D*2);
                uint32_t *pp = (uint32_t*)bP.contents; pp[0] = Sq; pp[1] = Sk; pp[2] = H; pp[3] = win;
                *((float*)bSc.contents) = 0.0625f;
                MTLSize tg0 = MTLSizeMake(32, 1, 1), gr0 = MTLSizeMake(ceil_div(Sq, 32), H, 1);
                MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(si, MTLSizeMake(ceil_div(Sq, dx), H, 1));
                time_pso_us(q, psoB, {bQ, bK, bV, bOb, bP, bSc}, gr0, tg0, 1);
                time_pso_us(q, psoC, {bQ, bK, bV, bOc, bP, bSc}, grc, tgc, 1);
                for (size_t i = 0; i < (size_t)H*Sq*D; ++i) {
                    double e = std::fabs((double)bf16_to_f32(((uint16_t*)bOb.contents)[i]) - (double)bf16_to_f32(((uint16_t*)bOc.contents)[i]));
                    max_err_seen = std::max(max_err_seen, e);
                }
                if (max_err_seen > 0.05 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"max_err=%.5f\"}\n", max_err_seen); return 0; }
                if (si == 1) { benchBufsB = {bQ, bK, bV, bOb, bP, bSc}; benchBufsC = {bQ, bK, bV, bOc, bP, bSc}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc; }
            }
        } else if ([kind isEqualToString:@"w4a8_g64"]) {
            uint32_t shapes[2][3] = {{17, 67, 128}, {256, 512, 1024}};
            for (int si = 0; si < 2; ++si) {
                uint32_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2], ng = K / 64;
                id<MTLBuffer> bX = [dev newBufferWithLength:M*K options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSx = [dev newBufferWithLength:M*ng*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bW = [dev newBufferWithLength:N*ng*32 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSw = [dev newBufferWithLength:N*ng*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOb = [dev newBufferWithLength:M*N*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOc = [dev newBufferWithLength:M*N*2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bD = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                for (size_t i = 0; i < (size_t)M*K; ++i) ((int8_t*)bX.contents)[i] = (int8_t)((int)(i % 31) - 15);
                for (size_t i = 0; i < (size_t)M*ng; ++i) ((float*)bSx.contents)[i] = 0.02f;
                for (size_t i = 0; i < (size_t)N*ng*32; ++i) ((uint8_t*)bW.contents)[i] = (uint8_t)((i * 13 + 7) & 0xFF);
                for (size_t i = 0; i < (size_t)N*ng; ++i) ((_Float16*)bSw.contents)[i] = (_Float16)0.03f;
                memset(bOb.contents, 0xA5, M*N*2); memset(bOc.contents, 0xA5, M*N*2);
                uint32_t *pd = (uint32_t*)bD.contents; pd[0] = M; pd[1] = N; pd[2] = K;
                MTLSize tg0 = MTLSizeMake(16, 16, 1), gr0 = MTLSizeMake(ceil_div(N, 16), ceil_div(M, 16), 1);
                MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(si, MTLSizeMake(ceil_div(N, dx), ceil_div(M, dy), 1));
                time_pso_us(q, psoB, {bX, bSx, bW, bSw, bOb, bD}, gr0, tg0, 1);
                time_pso_us(q, psoC, {bX, bSx, bW, bSw, bOc, bD}, grc, tgc, 1);
                for (size_t i = 0; i < (size_t)M*N; ++i) {
                    double e = std::fabs((double)((_Float16*)bOb.contents)[i] - (double)((_Float16*)bOc.contents)[i]);
                    max_err_seen = std::max(max_err_seen, e);
                }
                if (max_err_seen > 0.05 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"max_err=%.5f\"}\n", max_err_seen); return 0; }
                if (si == 1) { benchBufsB = {bX, bSx, bW, bSw, bOb, bD}; benchBufsC = {bX, bSx, bW, bSw, bOc, bD}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc; }
            }
        } else if ([kind isEqualToString:@"routed_seg_bf16"]) {
            uint32_t E = 4, N = 256, K = 512, offs[5] = {0, 17, 17, 85, 192}, totR = 192, maxSeg = 107;
            id<MTLBuffer> bX = [dev newBufferWithLength:totR*K*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [dev newBufferWithLength:E*N*K*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOff = [dev newBufferWithBytes:offs length:sizeof(offs) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOb = [dev newBufferWithLength:totR*N*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOc = [dev newBufferWithLength:totR*N*2 options:MTLResourceStorageModeShared];
            uint32_t dims[4] = {E, N, K, maxSeg};
            id<MTLBuffer> bD = [dev newBufferWithBytes:dims length:sizeof(dims) options:MTLResourceStorageModeShared];
            for (size_t i = 0; i < (size_t)totR*K; ++i) ((uint16_t*)bX.contents)[i] = f32_to_bf16(0.15f * sinf((float)i * 0.09f));
            for (size_t i = 0; i < (size_t)E*N*K; ++i) ((uint16_t*)bW.contents)[i] = f32_to_bf16(0.15f * cosf((float)i * 0.04f));
            memset(bOb.contents, 0xA5, totR*N*2); memset(bOc.contents, 0xA5, totR*N*2);
            MTLSize tg0 = MTLSizeMake(16, 16, 1), gr0 = MTLSizeMake(ceil_div(N, 16), ceil_div(maxSeg, 16), E);
            MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(0, MTLSizeMake(ceil_div(N, dx), ceil_div(maxSeg, dy), E));
            time_pso_us(q, psoB, {bX, bW, bOff, bOb, bD}, gr0, tg0, 1);
            time_pso_us(q, psoC, {bX, bW, bOff, bOc, bD}, grc, tgc, 1);
            for (size_t i = 0; i < (size_t)totR*N; ++i) {
                double e = std::fabs((double)bf16_to_f32(((uint16_t*)bOb.contents)[i]) - (double)bf16_to_f32(((uint16_t*)bOc.contents)[i]));
                max_err_seen = std::max(max_err_seen, e);
            }
            if (max_err_seen > 0.08 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"max_err=%.5f\"}\n", max_err_seen); return 0; }
            benchBufsB = {bX, bW, bOff, bOb, bD}; benchBufsC = {bX, bW, bOff, bOc, bD}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc;
        } else if ([kind isEqualToString:@"qkv_affine6"]) {
            uint32_t M = 192, Dq = 256, Dkv = 64, K = 512, Ntot = Dq + 2*Dkv, ng = K / 32;
            id<MTLBuffer> bX = [dev newBufferWithLength:M*K*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bL4 = [dev newBufferWithLength:Ntot*ng*16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bH2 = [dev newBufferWithLength:Ntot*ng*8 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSc = [dev newBufferWithLength:Ntot*ng*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bBi = [dev newBufferWithLength:Ntot*ng*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQb = [dev newBufferWithLength:M*Dq*2 options:MTLResourceStorageModeShared], bQc = [dev newBufferWithLength:M*Dq*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKb = [dev newBufferWithLength:M*Dkv*2 options:MTLResourceStorageModeShared], bKc = [dev newBufferWithLength:M*Dkv*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVb = [dev newBufferWithLength:M*Dkv*2 options:MTLResourceStorageModeShared], bVc = [dev newBufferWithLength:M*Dkv*2 options:MTLResourceStorageModeShared];
            uint32_t dims[4] = {M, Dq, Dkv, K};
            id<MTLBuffer> bD = [dev newBufferWithBytes:dims length:sizeof(dims) options:MTLResourceStorageModeShared];
            for (size_t i = 0; i < (size_t)M*K; ++i) ((uint16_t*)bX.contents)[i] = f32_to_bf16(0.2f * sinf((float)i * 0.1f));
            for (size_t i = 0; i < (size_t)Ntot*ng*16; ++i) ((uint8_t*)bL4.contents)[i] = (uint8_t)(i * 19 + 3);
            for (size_t i = 0; i < (size_t)Ntot*ng*8; ++i) ((uint8_t*)bH2.contents)[i] = (uint8_t)(i * 7 + 1);
            for (size_t i = 0; i < (size_t)Ntot*ng; ++i) { ((_Float16*)bSc.contents)[i] = (_Float16)0.01f; ((_Float16*)bBi.contents)[i] = (_Float16)(-0.32f); }
            memset(bQb.contents, 0xA5, M*Dq*2); memset(bQc.contents, 0xA5, M*Dq*2);
            memset(bKb.contents, 0xA5, M*Dkv*2); memset(bKc.contents, 0xA5, M*Dkv*2);
            memset(bVb.contents, 0xA5, M*Dkv*2); memset(bVc.contents, 0xA5, M*Dkv*2);
            MTLSize tg0 = MTLSizeMake(16, 16, 1), gr0 = MTLSizeMake(ceil_div(Ntot, 16), ceil_div(M, 16), 1);
            MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(0, MTLSizeMake(ceil_div(Ntot, dx), ceil_div(M, dy), 1));
            time_pso_us(q, psoB, {bX, bL4, bH2, bSc, bBi, bQb, bKb, bVb, bD}, gr0, tg0, 1);
            time_pso_us(q, psoC, {bX, bL4, bH2, bSc, bBi, bQc, bKc, bVc, bD}, grc, tgc, 1);
            for (size_t i = 0; i < (size_t)M*Dq; ++i) max_err_seen = std::max(max_err_seen, (double)std::fabs(bf16_to_f32(((uint16_t*)bQb.contents)[i]) - bf16_to_f32(((uint16_t*)bQc.contents)[i])));
            for (size_t i = 0; i < (size_t)M*Dkv; ++i) {
                max_err_seen = std::max(max_err_seen, (double)std::fabs(bf16_to_f32(((uint16_t*)bKb.contents)[i]) - bf16_to_f32(((uint16_t*)bKc.contents)[i])));
                max_err_seen = std::max(max_err_seen, (double)std::fabs(bf16_to_f32(((uint16_t*)bVb.contents)[i]) - bf16_to_f32(((uint16_t*)bVc.contents)[i])));
            }
            if (max_err_seen > 0.08 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"max_err=%.5f\"}\n", max_err_seen); return 0; }
            benchBufsB = {bX, bL4, bH2, bSc, bBi, bQb, bKb, bVb, bD}; benchBufsC = {bX, bL4, bH2, bSc, bBi, bQc, bKc, bVc, bD}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc;
        } else if ([kind isEqualToString:@"paged_mla_d128"]) {
            uint32_t Nq = 32, H = 16, Ksel = 9, Npages = 32, D = 128;
            id<MTLBuffer> bQ = [dev newBufferWithLength:Nq*H*D*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKV = [dev newBufferWithLength:Npages*16*2*D*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bTbl = [dev newBufferWithLength:Nq*Ksel*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOb = [dev newBufferWithLength:Nq*H*D*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOc = [dev newBufferWithLength:Nq*H*D*2 options:MTLResourceStorageModeShared];
            uint32_t params[4] = {Nq, H, Ksel, Npages};
            id<MTLBuffer> bP = [dev newBufferWithBytes:params length:16 options:MTLResourceStorageModeShared];
            float sc = 0.0883883f;
            id<MTLBuffer> bSc = [dev newBufferWithBytes:&sc length:4 options:MTLResourceStorageModeShared];
            for (size_t i = 0; i < (size_t)Nq*H*D; ++i) ((uint16_t*)bQ.contents)[i] = f32_to_bf16(0.2f * cosf((float)i * 0.03f));
            for (size_t i = 0; i < (size_t)Npages*32*D; ++i) ((uint16_t*)bKV.contents)[i] = f32_to_bf16(0.2f * sinf((float)i * 0.05f));
            for (uint32_t qi = 0; qi < Nq; ++qi)
                for (uint32_t s = 0; s < Ksel; ++s)
                    ((int32_t*)bTbl.contents)[qi*Ksel + s] = (s == Ksel - 1) ? -1 : (int32_t)((qi*3 + s*5) % Npages);
            memset(bOb.contents, 0xA5, Nq*H*D*2); memset(bOc.contents, 0xA5, Nq*H*D*2);
            MTLSize tg0 = MTLSizeMake(16, 8, 1), gr0 = MTLSizeMake(ceil_div(Nq, 16), ceil_div(H, 8), 1);
            MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(0, MTLSizeMake(Nq, ceil_div(H, dy), 1));
            time_pso_us(q, psoB, {bQ, bKV, bTbl, bOb, bP, bSc}, gr0, tg0, 1);
            time_pso_us(q, psoC, {bQ, bKV, bTbl, bOc, bP, bSc}, grc, tgc, 1);
            for (size_t i = 0; i < (size_t)Nq*H*D; ++i) max_err_seen = std::max(max_err_seen, (double)std::fabs(bf16_to_f32(((uint16_t*)bOb.contents)[i]) - bf16_to_f32(((uint16_t*)bOc.contents)[i])));
            if (max_err_seen > 0.05 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"max_err=%.5f\"}\n", max_err_seen); return 0; }
            benchBufsB = {bQ, bKV, bTbl, bOb, bP, bSc}; benchBufsC = {bQ, bKV, bTbl, bOc, bP, bSc}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc;
        } else if ([kind isEqualToString:@"ho_hybrid_metal"] || [kind isEqualToString:@"trn_hybrid_metal"]) {
            // Test S=1 (stride=32), ragged S=19 (stride=32), and production prefill S=512, C=4096 (4 MB/plane, well above CB floor)!
            uint32_t s_cases[3] = {1, 19, 512};
            uint32_t c_cases[3] = {1024, 1024, 4096};
            benchInner = 16;
            for (int ci = 0; ci < 3; ++ci) {
                uint32_t S = s_cases[ci], C = c_cases[ci];
                uint32_t stride = ((S + 31u) / 32u) * 32u; // 64B IOSurface FP16 row stride!
                uint32_t p[4] = {S, C, stride, stride};
                id<MTLBuffer> bP = [dev newBufferWithBytes:p length:16 options:MTLResourceStorageModeShared];
                if ([kind isEqualToString:@"ho_hybrid_metal"]) {
                    id<MTLBuffer> bTr = [dev newBufferWithLength:(size_t)S*C*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bAn = [dev newBufferWithLength:(size_t)C*stride*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bGt = [dev newBufferWithLength:(size_t)C*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bNb = [dev newBufferWithLength:(size_t)C*stride*2 options:MTLResourceStorageModeShared], bNc = [dev newBufferWithLength:(size_t)C*stride*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bFb = [dev newBufferWithLength:(size_t)S*C*2 options:MTLResourceStorageModeShared], bFc = [dev newBufferWithLength:(size_t)S*C*2 options:MTLResourceStorageModeShared];
                    for (size_t i = 0; i < (size_t)S*C; ++i) ((_Float16*)bTr.contents)[i] = (_Float16)(0.3f * sinf((float)(i % 4093) * 0.07f));
                    for (size_t i = 0; i < (size_t)C*stride; ++i) ((_Float16*)bAn.contents)[i] = (_Float16)(0.2f * cosf((float)(i % 4091) * 0.09f));
                    for (size_t i = 0; i < C; ++i) ((_Float16*)bGt.contents)[i] = (_Float16)(0.25f + 0.5f * sinf((float)i * 0.05f));
                    memset(bNb.contents, 0xA5, (size_t)C*stride*2); memset(bNc.contents, 0xA5, (size_t)C*stride*2);
                    memset(bFb.contents, 0xA5, (size_t)S*C*2); memset(bFc.contents, 0xA5, (size_t)S*C*2);
                    MTLSize tg0 = MTLSizeMake(64, 1, 1), gr0 = MTLSizeMake(ceil_div(C, 64), 1, 1);
                    MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(ci, MTLSizeMake(ceil_div(C, dx), ceil_div(stride, dy), 1));
                    time_pso_us(q, psoB, {bTr, bAn, bGt, bNb, bFb, bP}, gr0, tg0, 1);
                    time_pso_us(q, psoC, {bTr, bAn, bGt, bNc, bFc, bP}, grc, tgc, 1);
                    for (size_t i = 0; i < (size_t)C*stride; ++i) max_err_seen = std::max(max_err_seen, std::fabs((double)((_Float16*)bNb.contents)[i] - (double)((_Float16*)bNc.contents)[i]));
                    for (size_t i = 0; i < (size_t)S*C; ++i) max_err_seen = std::max(max_err_seen, std::fabs((double)((_Float16*)bFb.contents)[i] - (double)((_Float16*)bFc.contents)[i]));
                    if (max_err_seen > 1e-3 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"S=%u stride=%u max_err=%.5f\"}\n", S, stride, max_err_seen); return 0; }
                    if (ci == 2) { benchBufsB = {bTr, bAn, bGt, bNb, bFb, bP}; benchBufsC = {bTr, bAn, bGt, bNc, bFc, bP}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc; }
                } else {
                    float sc = 0.5f;
                    id<MTLBuffer> bSc = [dev newBufferWithBytes:&sc length:4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bXt = [dev newBufferWithLength:(size_t)S*C*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bGt = [dev newBufferWithLength:(size_t)S*C*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bAp = [dev newBufferWithLength:(size_t)C*stride*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bNb = [dev newBufferWithLength:(size_t)C*stride*2 options:MTLResourceStorageModeShared], bNc = [dev newBufferWithLength:(size_t)C*stride*2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bYb = [dev newBufferWithLength:(size_t)S*C*2 options:MTLResourceStorageModeShared], bYc = [dev newBufferWithLength:(size_t)S*C*2 options:MTLResourceStorageModeShared];
                    for (size_t i = 0; i < (size_t)S*C; ++i) {
                        ((uint16_t*)bXt.contents)[i] = f32_to_bf16(0.25f * sinf((float)(i % 4093) * 0.07f));
                        ((uint16_t*)bGt.contents)[i] = f32_to_bf16(0.4f * cosf((float)(i % 4091) * 0.05f));
                    }
                    for (size_t i = 0; i < (size_t)C*stride; ++i) ((_Float16*)bAp.contents)[i] = (_Float16)(0.3f * sinf((float)(i % 4079) * 0.11f));
                    memset(bNb.contents, 0xA5, (size_t)C*stride*2); memset(bNc.contents, 0xA5, (size_t)C*stride*2);
                    memset(bYb.contents, 0xA5, (size_t)S*C*2); memset(bYc.contents, 0xA5, (size_t)S*C*2);
                    MTLSize tg0 = MTLSizeMake(64, 1, 1), gr0 = MTLSizeMake(ceil_div(C, 64), 1, 1);
                    MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(ci, MTLSizeMake(ceil_div(C, dx), ceil_div(stride, dy), 1));
                    time_pso_us(q, psoB, {bXt, bAp, bGt, bNb, bYb, bP, bSc}, gr0, tg0, 1);
                    time_pso_us(q, psoC, {bXt, bAp, bGt, bNc, bYc, bP, bSc}, grc, tgc, 1);
                    for (size_t i = 0; i < (size_t)C*stride; ++i) max_err_seen = std::max(max_err_seen, std::fabs((double)((_Float16*)bNb.contents)[i] - (double)((_Float16*)bNc.contents)[i]));
                    for (size_t i = 0; i < (size_t)S*C; ++i) max_err_seen = std::max(max_err_seen, (double)std::fabs(bf16_to_f32(((uint16_t*)bYb.contents)[i]) - bf16_to_f32(((uint16_t*)bYc.contents)[i])));
                    if (max_err_seen > 0.02 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"S=%u max_err=%.5f\"}\n", S, max_err_seen); return 0; }
                    if (ci == 2) { benchBufsB = {bXt, bAp, bGt, bNb, bYb, bP, bSc}; benchBufsC = {bXt, bAp, bGt, bNc, bYc, bP, bSc}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc; }
                }
            }
        } else if ([kind isEqualToString:@"ho_antitrap_s1_gemv"]) {
            uint32_t N = 4096, K = 3072;
            id<MTLBuffer> bA = [dev newBufferWithLength:K*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [dev newBufferWithLength:(size_t)N*K*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bBi = [dev newBufferWithLength:N*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOb = [dev newBufferWithLength:N*4 options:MTLResourceStorageModeShared], bOc = [dev newBufferWithLength:N*4 options:MTLResourceStorageModeShared];
            uint32_t dims[2] = {N, K};
            id<MTLBuffer> bD = [dev newBufferWithBytes:dims length:8 options:MTLResourceStorageModeShared];
            for (size_t i = 0; i < K; ++i) ((_Float16*)bA.contents)[i] = (_Float16)(0.1f * sinf((float)i * 0.1f));
            for (size_t i = 0; i < (size_t)N*K; ++i) ((_Float16*)bW.contents)[i] = (_Float16)(0.05f * cosf((float)(i % 997) * 0.03f));
            for (size_t i = 0; i < N; ++i) ((float*)bBi.contents)[i] = 0.25f;
            memset(bOb.contents, 0xA5, N*4); memset(bOc.contents, 0xA5, N*4);
            MTLSize tg0 = MTLSizeMake(64, 1, 1), gr0 = MTLSizeMake(ceil_div(N, 64), 1, 1);
            MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(0, MTLSizeMake(ceil_div(N, dx), 1, 1));
            time_pso_us(q, psoB, {bA, bW, bBi, bOb, bD}, gr0, tg0, 1);
            time_pso_us(q, psoC, {bA, bW, bBi, bOc, bD}, grc, tgc, 1);
            for (size_t i = 0; i < N; ++i) max_err_seen = std::max(max_err_seen, (double)std::fabs(((float*)bOb.contents)[i] - ((float*)bOc.contents)[i]));
            if (max_err_seen > 0.03 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"max_err=%.5f\"}\n", max_err_seen); return 0; }
            benchBufsB = {bA, bW, bBi, bOb, bD}; benchBufsC = {bA, bW, bBi, bOc, bD}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc;
        } else if ([kind isEqualToString:@"trn_antitrap_s1_q8"]) {
            uint32_t N = 4096, K = 3072, nb = K / 32;
            size_t blkSz = 34;
            id<MTLBuffer> bA = [dev newBufferWithLength:K*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [dev newBufferWithLength:(size_t)N*nb*blkSz options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOb = [dev newBufferWithLength:N*4 options:MTLResourceStorageModeShared], bOc = [dev newBufferWithLength:N*4 options:MTLResourceStorageModeShared];
            uint32_t dims[2] = {N, K};
            id<MTLBuffer> bD = [dev newBufferWithBytes:dims length:8 options:MTLResourceStorageModeShared];
            for (size_t i = 0; i < K; ++i) ((float*)bA.contents)[i] = 0.1f * sinf((float)i * 0.1f);
            uint8_t *pw = (uint8_t*)bW.contents;
            for (size_t i = 0; i < (size_t)N*nb; ++i) {
                *(_Float16*)(pw + i*blkSz) = (_Float16)0.02f;
                for (size_t j = 2; j < blkSz; ++j) pw[i*blkSz + j] = (uint8_t)((i + j*11) & 0xFF);
            }
            memset(bOb.contents, 0xA5, N*4); memset(bOc.contents, 0xA5, N*4);
            MTLSize tg0 = MTLSizeMake(64, 1, 1), gr0 = MTLSizeMake(ceil_div(N, 64), 1, 1);
            MTLSize tgc = MTLSizeMake(tx, ty, tz), grc = pick_cand_grid(0, MTLSizeMake(ceil_div(N, dx), 1, 1));
            time_pso_us(q, psoB, {bA, bW, bOb, bD}, gr0, tg0, 1);
            time_pso_us(q, psoC, {bA, bW, bOc, bD}, grc, tgc, 1);
            for (size_t i = 0; i < N; ++i) max_err_seen = std::max(max_err_seen, (double)std::fabs(((float*)bOb.contents)[i] - ((float*)bOc.contents)[i]));
            if (max_err_seen > 0.02 || std::isnan(max_err_seen)) { printf("{\"status\":\"incorrect\",\"error\":\"max_err=%.5f\"}\n", max_err_seen); return 0; }
            benchBufsB = {bA, bW, bOb, bD}; benchBufsC = {bA, bW, bOc, bD}; benchGridB = gr0; benchTgB = tg0; benchGridC = grc; benchTgC = tgc;
        }

        // 5-round Palindromic ABBA GPU timestamp timing
        time_pso_us(q, psoB, benchBufsB, benchGridB, benchTgB, 3);
        time_pso_us(q, psoC, benchBufsC, benchGridC, benchTgC, 3);
        std::vector<double> tb, tc;
        for (int r = 0; r < 5; ++r) {
            const char *ord = (r % 2 == 0) ? "BCCB" : "CBBC";
            for (int a = 0; a < 4; ++a) {
                if (ord[a] == 'B') tb.push_back(time_pso_us(q, psoB, benchBufsB, benchGridB, benchTgB, benchInner));
                else tc.push_back(time_pso_us(q, psoC, benchBufsC, benchGridC, benchTgC, benchInner));
            }
        }
        std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
        double medB = tb[tb.size()/2], medC = tc[tc.size()/2];
        double sp = medB / std::max(medC, 1e-6);
        printf("{\"status\":\"correct\",\"speedup\":%.4f,\"baseline_us\":%.2f,\"candidate_us\":%.2f,\"static_tg_bytes\":%lu,\"max_err\":%.6f}\n",
               sp, medB, medC, (unsigned long)tgC, max_err_seen);
    }
    return 0;
}
'''


def _metal_test_shape_envs(verify_kind: str) -> list[dict[str, int]]:
    if verify_kind == "q4sub64_gateup":
        return [{"M": 19, "N": 37, "K": 128}, {"M": 256, "N": 512, "K": 1024}]
    if verify_kind == "bf16_win_attn_d256":
        return [{"Sq": 19, "Sk": 19, "H": 2, "win": 13, "D": 256}, {"Sq": 128, "Sk": 128, "H": 8, "win": 64, "D": 256}]
    if verify_kind == "w4a8_g64":
        return [{"M": 17, "N": 67, "K": 128}, {"M": 256, "N": 512, "K": 1024}]
    if verify_kind == "routed_seg_bf16":
        return [{"E": 4, "N": 256, "K": 512, "max_seg": 107, "maxSeg": 107, "totR": 192}]
    if verify_kind == "qkv_affine6":
        return [{"M": 192, "Dq": 256, "Dkv": 64, "K": 512, "N_total": 384, "Ntot": 384, "N": 384}]
    if verify_kind == "paged_mla_d128":
        return [{"Nq": 32, "H": 16, "Ksel": 9, "K_sel": 9, "Npages": 32, "D": 128}]
    if verify_kind in ("ho_hybrid_metal", "trn_hybrid_metal"):
        out = []
        for s_v, c_v in ((1, 1024), (19, 1024), (512, 4096)):
            st_v = ((s_v + 31) // 32) * 32
            out.append({"S": s_v, "C": c_v, "stride": st_v, "in_stride": st_v, "out_stride": st_v, "next_stride": st_v, "side_stride": st_v})
        return out
    if verify_kind in ("ho_antitrap_s1_gemv", "trn_antitrap_s1_q8"):
        return [{"N": 4096, "K": 3072, "num_out": 4096, "inner_len": 3072}]
    return [{}]


def _eval_grid_dim_expr(expr: Any, env_vars: dict[str, int], default_v: int = 1) -> int:
    if isinstance(expr, (int, float)):
        return max(1, int(expr))
    s = str(expr).strip()
    if not s:
        return max(1, default_v)
    if s.isdigit():
        return max(1, int(s))
    # Remove C integer suffixes like 16u, 32U
    s_clean = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Replace single `/` with integer floor division `//` so C expressions like `(N + 3) / 4` match C/MSL integer arithmetic
    s_clean = re.sub(r"(?<![/])/(?![/])", "//", s_clean)
    ns = {
        "__builtins__": {},
        "ceil_div": lambda a, b: (int(a) + int(b) - 1) // max(int(b), 1),
        "min": min,
        "max": max,
        **env_vars,
    }
    try:
        val = int(eval(s_clean, ns, {}))
        return max(1, val)
    except Exception:
        return max(1, default_v)


def _as_3tuple_list(val: Any, default_3: list[Any]) -> list[Any]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return [int(val), 1, 1]
    if isinstance(val, str) and val.strip():
        return [val.strip(), 1, 1]
    if isinstance(val, (list, tuple)) and len(val) > 0:
        out = list(val[:3])
        while len(out) < 3:
            out.append(1)
        return out
    return list(default_3)


def parse_grid_divisors(dispatch: dict[str, Any]) -> tuple[list[int], list[int]]:
    if not isinstance(dispatch, dict):
        dispatch = {}
    raw_th = _as_3tuple_list(dispatch.get("threads"), [128, 1, 1])
    threads: list[int] = []
    for x in raw_th:
        try:
            threads.append(max(1, int(x)))
        except Exception:
            threads.append(128 if not threads else 1)
    while len(threads) < 3:
        threads.append(1)
    divs = [1, 1]
    grid = _as_3tuple_list(dispatch.get("grid"), ["1", "1", "1"])
    for idx in range(min(2, len(grid))):
        g_str = str(grid[idx])
        m = re.search(r"ceil_div\([^,]+,\s*(\d+)[uUlL]*\)", g_str)
        if not m:
            m = re.search(r"//\s*(\d+)[uUlL]*|\b/\s*(\d+)[uUlL]*", g_str)
        grp = next((g for g in (m.groups() if m else ()) if g), None)
        divs[idx] = int(grp) if grp else (int(g_str) if g_str.isdigit() and int(g_str) > 0 else threads[idx])
    return threads[:3], divs


def build_metal_verify_spec(
    *,
    verify_kind: str,
    function_name: str,
    baseline_code: str,
    candidate_code: str,
    metal_std: str,
    dispatch: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(dispatch, dict):
        dispatch = {}
    th, dv = parse_grid_divisors(dispatch)
    raw_grid = _as_3tuple_list(dispatch.get("grid"), [1, 1, 1])
    while len(raw_grid) < 3:
        raw_grid.append(1)
    cand_grids: list[list[int]] = []
    for env_v in _metal_test_shape_envs(verify_kind):
        cand_grids.append([
            _eval_grid_dim_expr(raw_grid[0], env_v, 1),
            _eval_grid_dim_expr(raw_grid[1], env_v, 1),
            _eval_grid_dim_expr(raw_grid[2], env_v, 1),
        ])
    return {
        "verify_kind": verify_kind,
        "function_name": function_name,
        "baseline_code": baseline_code,
        "candidate_code": candidate_code,
        "metal_std": metal_std,
        "cand_threads": th,
        "cand_grid_div": dv,
        "cand_grids": cand_grids,
    }


def run_remote_ane_python_batch(ane_host: str, ane_python: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not items:
        return []
    with tempfile.TemporaryDirectory(prefix="ane_eval_") as td:
        in_p = Path(td) / "in.json"
        py_p = Path(td) / "harness.py"
        in_p.write_text(json.dumps({"items": items}), encoding="utf-8")
        py_p.write_text(REMOTE_ANE_PYTHON_HARNESS, encoding="utf-8")
        if ane_host in ("local", "127.0.0.1", "localhost"):
            env = {**os.environ, "TMPDIR": td}
            r = subprocess.run([ane_python, str(py_p), str(in_p)], env=env, capture_output=True, text=True, check=True, timeout=1800)
            return json.loads(r.stdout.strip().splitlines()[-1])
        tag = f"ane_ev_{int(time.time()*1000)}_{os.getpid()}"
        subprocess.run(["scp", "-q", str(in_p), f"{ane_host}:/tmp/{tag}.json"], check=True, timeout=30)
        subprocess.run(["scp", "-q", str(py_p), f"{ane_host}:/tmp/{tag}.py"], check=True, timeout=30)
        clean_ane_py = ane_python.strip().split()[-1] if ane_python and ane_python.strip() else "python3"
        remote_cmd = (
            "export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES; "
            f"ANE_PY={clean_ane_py!r}; "
            "if [ \"$ANE_PY\" = 'python3' ] || [ ! -x \"$ANE_PY\" ] || ! \"$ANE_PY\" -c 'import numpy, coremltools' >/dev/null 2>&1; then "
            "  for cand in $HOME/.xray_ane_venv/bin/python /tmp/xray_ane_venv/bin/python /Users/jasontitus/experiments/layerstream/.venv/bin/python /opt/homebrew/anaconda3/bin/python3 /opt/homebrew/bin/python3 /usr/bin/python3; do "
            "    if [ -x \"$cand\" ] && \"$cand\" -c 'import numpy, coremltools' >/dev/null 2>&1; then ANE_PY=\"$cand\"; break; fi; "
            "  done; "
            "fi; "
            f"mkdir -p /tmp/{tag}_tmp; "
            f"rc=0; TMPDIR=/tmp/{tag}_tmp \"$ANE_PY\" /tmp/{tag}.py /tmp/{tag}.json || rc=$?; "
            f"rm -rf /tmp/{tag}_tmp /tmp/{tag}.py /tmp/{tag}.json /private/var/folders/*/*/C/com.apple.e5rt* /private/var/folders/*/*/C/com.apple.CoreML* 2>/dev/null || true; exit $rc"
        )
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", ane_host, remote_cmd],
            capture_output=True,
            text=True,
            check=True,
            timeout=1800,
        )
        return json.loads(r.stdout.strip().splitlines()[-1])


def run_remote_metal_verify(metal_host: str, spec: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mtl_ev_") as td:
        in_p = Path(td) / "spec.json"
        mm_p = Path(td) / "runner.mm"
        in_p.write_text(json.dumps(spec), encoding="utf-8")
        mm_p.write_text(REMOTE_METAL_HARNESS_OBJC, encoding="utf-8")
        tag = f"mtl_ev_{int(time.time()*1000)}_{os.getpid()}"
        if metal_host in ("local", "127.0.0.1", "localhost"):
            bin_p = Path(td) / "runner"
            subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", str(mm_p), "-o", str(bin_p)], check=True)
            r = subprocess.run([str(bin_p), str(in_p)], capture_output=True, text=True, check=True, timeout=180)
            return json.loads(r.stdout.strip().splitlines()[-1])
        subprocess.run(["scp", "-q", str(in_p), f"{metal_host}:/tmp/{tag}.json"], check=True, timeout=30)
        subprocess.run(["scp", "-q", str(mm_p), f"{metal_host}:/tmp/{tag}.mm"], check=True, timeout=30)
        cmd = (
            "if [ -d /Applications/Xcode.app/Contents/Developer ]; then export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer; fi; "
            f"clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation /tmp/{tag}.mm -o /tmp/{tag}.bin && "
            f"python3 -c 'import fcntl,subprocess,sys; lk=open(\"/tmp/_xray_ane_eval_host.lock\",\"a+\"); fcntl.flock(lk,fcntl.LOCK_EX); rc=subprocess.call(sys.argv[1:]); fcntl.flock(lk,fcntl.LOCK_UN); raise SystemExit(rc)' /tmp/{tag}.bin /tmp/{tag}.json; "
            f"rc=$?; rm -f /tmp/{tag}.mm /tmp/{tag}.bin /tmp/{tag}.json; exit $rc"
        )
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", metal_host, cmd], capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError(f"Remote Metal verify failed on {metal_host} (rc={r.returncode}): {r.stderr[:600]} | {r.stdout[:400]}")
        return json.loads(r.stdout.strip().splitlines()[-1])


def selftest_all_packs(*, ane_host: str, ane_python: str, m40_metal_host: str, m31_metal_host: str) -> dict[str, Any]:
    """Hardware-verify ALL 6 new Metal 4.0 NAX tasks + ALL 8 new ANE/Hybrid tasks + ALL 8 sealed holdout_ane_hybrid_8 tasks!"""
    from build_mistral5_stage5_nax_ane_pack import (
        get_ane_and_hybrid_training_tasks,
        get_nax_m40_remediation_tasks,
        get_sealed_holdout_ane_hybrid_8_specs,
    )

    results: dict[str, Any] = {"nax_m40_training_tasks": {}, "ane_hybrid_training_tasks": {}, "holdout_ane_hybrid_8": {}}

    # 1. Verify all 6 new Metal 4.0 NAX tasks (AND verify their Turn-1 broken drafts actually fail compile/32KB check!)
    for t in get_nax_m40_remediation_tasks():
        res_ok = run_remote_metal_verify(
            m40_metal_host,
            build_metal_verify_spec(
                verify_kind=t["verify_kind"],
                function_name=t["kernel_name"],
                baseline_code=t["baseline_code"],
                candidate_code=t["champion_code"],
                metal_std="metal4.0",
                dispatch=t["champion_dispatch"],
            ),
        )
        res_brk = run_remote_metal_verify(
            m40_metal_host,
            build_metal_verify_spec(
                verify_kind=t["verify_kind"],
                function_name=t["kernel_name"],
                baseline_code=t["baseline_code"],
                candidate_code=t["broken_draft"],
                metal_std="metal4.0",
                dispatch=t["broken_dispatch"],
            ),
        )
        if res_ok.get("status") != "correct" or float(res_ok.get("speedup", 0.0)) < 1.15:
            raise RuntimeError(f"NAX champion failed hardware verification: {t['task_id']} -> {res_ok}")
        if res_brk.get("status") == "correct":
            raise RuntimeError(f"NAX broken Turn-1 draft unexpectedly passed on {t['task_id']}!")
        results["nax_m40_training_tasks"][t["task_id"]] = {"champion": res_ok, "broken_draft_rejected_as": res_brk.get("status")}

    # 2. Verify all 8 new ANE / Hybrid / Anti-Trap training tasks
    ane_py_batch = []
    kind_map = {
        "trn_ane_mil_conv1x1_ffn_swiglu_bchw": ("trn_mil_swiglu", "build_ffn_swiglu_mil"),
        "trn_ane_mil_sram_chunked_lm_head": ("trn_mil_sram_lm", "build_wide_lm_head_mil"),
        "trn_ane_mil_subnormal_rmsnorm_softplus_guard": ("trn_mil_safe_norm", "build_deltanorm_gate_mil"),
        "trn_ane_aneforge_e5rt_q4sat_and_slot_hygiene": ("trn_py_aneforge_mlp", "run_batched_encoder_mlp"),
        "trn_ane_c_whisper_conv1d_stem_iosurface_offload": ("trn_c_audio_stem", "audio_conv3_gelu_proj1_stem"),
        "trn_ane_antitrap_dual_streaming_bw_contention": ("trn_c_narrow_i8", "narrow_s2_group64_i8_proj"),
    }
    for a in get_ane_and_hybrid_training_tasks():
        tid = a["task_id"]
        p_blocks = [b.strip() for _, b in CODE_FENCE_RE.findall(a["prompt"])]
        b_code = p_blocks[0]
        if tid in kind_map:
            vk, fn = kind_map[tid]
            ane_py_batch.append({"task_id": tid, "verify_kind": vk, "function_name": fn, "baseline_code": b_code, "candidate_code": a["champion_code"]})
        elif tid == "trn_hybrid_gpu_ane_iosurface_64b_stride_shexp":
            r_hy = run_remote_metal_verify(
                m31_metal_host,
                build_metal_verify_spec(
                    verify_kind="trn_hybrid_metal",
                    function_name="hybrid_iosurface_pack_and_fuse",
                    baseline_code=b_code,
                    candidate_code=a["champion_code"],
                    metal_std="metal3.1",
                    dispatch=a["champion_dispatch"],
                ),
            )
            if r_hy.get("status") != "correct" or float(r_hy.get("speedup", 0.0)) < 1.15:
                raise RuntimeError(f"Hybrid training task failed verification: {tid} -> {r_hy}")
            results["ane_hybrid_training_tasks"][tid] = r_hy
        elif tid == "trn_ane_antitrap_s1_streaming_gemv_keep_on_gpu":
            r_at = run_remote_metal_verify(
                m31_metal_host,
                build_metal_verify_spec(
                    verify_kind="trn_antitrap_s1_q8",
                    function_name="decode_s1_q8_gemv",
                    baseline_code=b_code,
                    candidate_code=a["champion_code"],
                    metal_std="metal3.1",
                    dispatch=a["champion_dispatch"],
                ),
            )
            if r_at.get("status") != "correct" or float(r_at.get("speedup", 0.0)) < 1.15:
                raise RuntimeError(f"Anti-trap GPU GEMV failed verification: {tid} -> {r_at}")
            results["ane_hybrid_training_tasks"][tid] = r_at

    for r_item in run_remote_ane_python_batch(ane_host, ane_python, ane_py_batch):
        min_sp = 0.90 if "subnormal" in str(r_item.get("task_id", "")) else 1.10
        if r_item.get("status") != "correct" or float(r_item.get("speedup", 0.0)) < min_sp:
            raise RuntimeError(f"ANE training task failed silicon verification: {r_item}")
        results["ane_hybrid_training_tasks"][r_item["task_id"]] = r_item

    # 3. Verify all 8 sealed holdout_ane_hybrid_8 reference champions!
    ho_py_batch = []
    for h in get_sealed_holdout_ane_hybrid_8_specs():
        tid = h["task_id"]
        vk = h["verify_kind"]
        if vk in ("ho_hybrid_metal", "ho_antitrap_s1_gemv"):
            r_m = run_remote_metal_verify(
                m31_metal_host,
                build_metal_verify_spec(
                    verify_kind=vk,
                    function_name=h["function_name"],
                    baseline_code=h["baseline_code"],
                    candidate_code=h["reference_champion_code"],
                    metal_std="metal3.1",
                    dispatch=h["reference_dispatch"],
                ),
            )
            if r_m.get("status") != "correct" or float(r_m.get("speedup", 0.0)) < 1.15:
                raise RuntimeError(f"Holdout Metal task failed verification: {tid} -> {r_m}")
            results["holdout_ane_hybrid_8"][tid] = r_m
        else:
            ho_py_batch.append({"task_id": tid, "verify_kind": vk, "function_name": h["function_name"], "baseline_code": h["baseline_code"], "candidate_code": h["reference_champion_code"]})

    for r_item in run_remote_ane_python_batch(ane_host, ane_python, ho_py_batch):
        min_sp = 0.90 if "subnormal" in str(r_item.get("task_id", "")) else 1.10
        if r_item.get("status") != "correct" or float(r_item.get("speedup", 0.0)) < min_sp:
            raise RuntimeError(f"Holdout ANE task failed silicon verification: {r_item}")
        results["holdout_ane_hybrid_8"][r_item["task_id"]] = r_item

    return results


def generate_k_rollouts(api_base: str, served_model: str, prompt_messages: list[dict[str, str]], k: int, max_tokens: int = 8192) -> list[dict[str, Any]]:
    temps = [0.0] + [round(0.20 + 0.12 * i, 2) for i in range(max(0, k - 1))]

    def _one(idx_temp: tuple[int, float]) -> dict[str, Any]:
        idx, temp = idx_temp
        body = {
            "model": served_model,
            "messages": prompt_messages,
            "temperature": temp,
            "top_p": 1.0 if temp == 0.0 else 0.95,
            "seed": 2026 + idx,
            "max_tokens": max_tokens,
            "reasoning_budget_tokens": 1280,
        }
        t0 = time.monotonic()
        last_exc: Exception | None = None
        data: dict[str, Any] = {}
        for attempt in range(4):
            req = urllib.request.Request(
                api_base.rstrip("/") + "/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=900.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                last_exc = None
                break
            except (TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return {
            "sample_idx": idx,
            "temperature": temp,
            "wall_s": round(time.monotonic() - t0, 3),
            "finish_reason": str(choice.get("finish_reason") or "stop"),
            "content": str(msg.get("content") or ""),
            "reasoning_content": str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
        }

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, k))) as pool:
        out = list(pool.map(_one, list(enumerate(temps[:k]))))
    out.sort(key=lambda x: int(x["sample_idx"]))
    return out


def score_holdout_rollouts(
    *,
    holdout_rows: list[dict[str, Any]],
    rollouts_by_task: dict[str, list[dict[str, Any]]],
    ane_host: str,
    ane_python: str,
    metal_host: str,
    k_max: int,
    margin: float = 1.15,
) -> dict[str, Any]:
    py_items = []
    scores_by_task: dict[str, list[dict[str, Any]]] = {r["task_id"]: [] for r in holdout_rows}

    try:
        from eval_stage_next_vs_baseline import apply_metal_xray_v21_repair_to_visible
    except Exception:
        apply_metal_xray_v21_repair_to_visible = None  # type: ignore[assignment]

    for r in holdout_rows:
        tid = r["task_id"]
        vk = r["verify_kind"]
        need_disp = vk in ("ho_hybrid_metal", "ho_antitrap_s1_gemv")
        for s in rollouts_by_task.get(tid, []):
            s_idx = int(s["sample_idx"])
            raw_content = str(s.get("content") or "")
            if need_disp and apply_metal_xray_v21_repair_to_visible is not None:
                raw_content, _ = apply_metal_xray_v21_repair_to_visible(raw_content, r, metal_std="metal3.1")
            try:
                code, disp = extract_code_and_dispatch(raw_content, need_dispatch=need_disp)
            except Exception as exc:
                scores_by_task[tid].append({"task_id": tid, "sample_idx": s_idx, "status": "parse_error", "error": str(exc)})
                continue
            if need_disp:
                res = run_remote_metal_verify(
                    metal_host,
                    build_metal_verify_spec(
                        verify_kind=vk,
                        function_name=r["function_name"],
                        baseline_code=r["baseline_code"],
                        candidate_code=code,
                        metal_std="metal3.1",
                        dispatch=disp,
                    ),
                )
                res["task_id"] = tid
                res["sample_idx"] = s_idx
                scores_by_task[tid].append(res)
            else:
                py_items.append({"task_id": tid, "sample_idx": s_idx, "verify_kind": vk, "function_name": r["function_name"], "baseline_code": r["baseline_code"], "candidate_code": code})

    for res in run_remote_ane_python_batch(ane_host, ane_python, py_items):
        scores_by_task[res["task_id"]].append(res)

    curve: dict[str, Any] = {}
    for k in [x for x in (1, 2, 4, 8) if x <= k_max]:
        comp_n, corr_n, fast_n = 0, 0, 0
        fleet_sps = []
        win_sps = []
        for r in holdout_rows:
            tid = r["task_id"]
            sub = [x for x in scores_by_task[tid] if int(x["sample_idx"]) < k]
            if any(x.get("status") in ("correct", "incorrect") for x in sub):
                comp_n += 1
            corr_sps = [float(x.get("speedup") or 0.0) for x in sub if x.get("status") == "correct"]
            task_margin = 0.90 if "subnormal" in tid else margin
            if corr_sps:
                corr_n += 1
                best = max(corr_sps)
                if best >= task_margin:
                    fast_n += 1
                    win_sps.append(best)
                    fleet_sps.append(best)
                else:
                    fleet_sps.append(max(1.0, best))
            else:
                fleet_sps.append(1.0)
        geomean = math.exp(sum(math.log(max(x, 1e-6)) for x in fleet_sps) / len(fleet_sps))
        win_sorted = sorted(win_sps)
        curve[f"k={k}"] = {
            "k": k,
            "total_tasks": len(holdout_rows),
            "compile_at_k": comp_n,
            "compile_pct": round(100.0 * comp_n / len(holdout_rows), 1),
            "correct_at_k": corr_n,
            "correct_pct": round(100.0 * corr_n / len(holdout_rows), 1),
            "verified_fast_at_k": fast_n,
            "verified_fast_pct": round(100.0 * fast_n / len(holdout_rows), 1),
            "median_winner_speedup_x": round(win_sorted[len(win_sorted) // 2], 4) if win_sorted else 0.0,
            "geomean_fleet_speedup_x": round(geomean, 4),
        }
    return {"scaling_curve": curve, "per_task_scores": scores_by_task}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout-jsonl", type=Path, default=REPO_ROOT / "benchmarks/holdout_ane_hybrid_8/holdout_ane_hybrid_8.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--api-base", default="http://127.0.0.1:18422/v1")
    ap.add_argument("--served-model", default="")
    ap.add_argument("--model-label", default="")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--ane-host", default="local")
    ap.add_argument("--ane-python", default="python3")
    ap.add_argument("--m40-metal-host", default="local")
    ap.add_argument("--m31-metal-host", default="local")
    ap.add_argument("--selftest-all", action="store_true")
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--allow-paid-cloud", action="store_true")
    args = ap.parse_args()

    assert_local_endpoint_only(args.api_base, allow_paid_cloud=args.allow_paid_cloud)
    write_holdout_sentinel(args.out_dir)

    if args.selftest_all:
        rep = selftest_all_packs(
            ane_host=args.ane_host,
            ane_python=args.ane_python,
            m40_metal_host=args.m40_metal_host,
            m31_metal_host=args.m31_metal_host,
        )
        out_f = args.out_dir / "silicon_selftest_receipts.json"
        out_f.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"selftest_all_passed": True, "receipt": str(out_f)}, indent=2))
        return 0

    rows = [json.loads(l) for l in args.holdout_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) != 8:
        raise RuntimeError(f"Expected 8 holdout tasks, got {len(rows)}")

    roll_p = args.out_dir / "generations.jsonl"
    roll_map: dict[str, list[dict[str, Any]]] = {}
    if roll_p.is_file():
        for ln in roll_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                samps = obj.get("samples") or []
                if all(str(s.get("content") or "").strip() for s in samps):
                    roll_map[obj["task_id"]] = samps

    if not args.score_only:
        if not args.served_model:
            raise ValueError("Pass --served-model <id> when generating rollouts")
        for r in rows:
            tid = r["task_id"]
            if len(roll_map.get(tid, [])) >= args.k:
                continue
            roll_map[tid] = generate_k_rollouts(args.api_base, args.served_model, r["prompt_messages"], args.k)
            roll_p.write_text(
                "".join(json.dumps({"task_id": k_tid, "samples": roll_map[k_tid]}) + "\n" for k_tid in sorted(roll_map)),
                encoding="utf-8",
            )

    if args.generate_only:
        print(json.dumps({"generated_tasks": len(roll_map), "out_dir": str(args.out_dir)}))
        return 0

    scored = score_holdout_rollouts(
        holdout_rows=rows,
        rollouts_by_task=roll_map,
        ane_host=args.ane_host,
        ane_python=args.ane_python,
        metal_host=args.m31_metal_host,
        k_max=args.k,
    )
    scored["model"] = args.model_label or args.served_model
    scored["ane_host"] = args.ane_host
    scored["metal_host"] = args.m31_metal_host
    (args.out_dir / "ane_hybrid_8_summary.json").write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scored["scaling_curve"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
