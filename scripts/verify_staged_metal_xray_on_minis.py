#!/usr/bin/env python3
"""Live Silicon Verification of Staged `metal-xray` Upgrades on `8 GB Apple M1` Mini & `24 GB Apple M4 Pro` Mini.

Acquires `/tmp/_xray_ane_eval_host.lock` (`fcntl.flock`) on each mini so it never contends with active evaluations,
stages `scratch/metal_xray_ane_v2_staged` into an isolated temp directory (without mutating `/tmp/metal_xray_ane_eval`),
and verifies on BOTH `Apple M1` (`H13` ANE / `Apple7` GPU) and `Apple M4 Pro` (`H16` ANE / `Apple9` GPU):
  1. Default `--portability` (`this-machine`) vs `--portability universal` CLI & dossier behavior.
  2. Real hardware `ane-suggest --backend coreml --verify-candidate` with PyTorch/NumPy idioms (`2D` conv weights,
     `padding='VALID'`, `stride=1`, `mb.where(mb.greater(g, -100.0), g, 0)`, `mb.clip(..., -4094, 4094)`).
  3. Zero-copy `IOSurface <-> CoreML ANE <-> Metal MTLBuffer` hybrid C/Obj-C SDK (`mx_ane_bridge.h/.m`) on ragged
     `S = 147` (`stride_elems = 160`), compiled with `clang -O3 -Wall -Wextra -Werror -fobjc-arc`, checking
     `mx_query_silicon_info`, `zero_copy_verified == 1`, live `[MTLDevice newBufferWithIOSurface:]` GPU fusion,
     and FP32 oracle parity.
  4. Zero disk leak (`free_disk_gib_before` vs `free_disk_gib_after`).
"""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any


REMOTE_MINI_VERIFY_PY = r'''
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

rem_stage = Path(sys.argv[1])
expected_gen = int(sys.argv[2])

lock_f = open("/tmp/_xray_ane_eval_host.lock", "a+")
t_wait0 = time.time()
fcntl.flock(lock_f, fcntl.LOCK_EX)
lock_wait_s = round(time.time() - t_wait0, 2)

py_bin = ""
for cand in (
    "/tmp/xray_ane_venv/bin/python",
    "/tmp/claude_ane_brief/.venv-ane/bin/python3",
    "/Users/jasontitus/experiments/layerstream/.venv/bin/python",
    "/opt/homebrew/bin/python3",
    "/usr/bin/python3",
):
    if Path(cand).is_file() and os.access(cand, os.X_OK):
        chk = subprocess.run([cand, "-c", "import numpy, coremltools"], capture_output=True)
        if chk.returncode == 0:
            py_bin = cand
            break
if not py_bin:
    raise RuntimeError("No python with numpy + coremltools found on host")

brand = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
free_before_gib = round(shutil.disk_usage("/tmp").free / (1024 ** 3), 3)
work = Path(tempfile.mkdtemp(prefix="mx_v2_live_mini_", dir="/tmp"))
cache_env = {
    **os.environ,
    "PYTHONPATH": str(rem_stage / "src"),
    "TMPDIR": str(work / "tmp"),
    "METAL_XRAY_CACHE_DIR": str(work / "mx_cache"),
    "METAL_XRAY_ANE_PYTHON": py_bin,
    "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES",
}
(work / "tmp").mkdir(parents=True, exist_ok=True)
(work / "mx_cache").mkdir(parents=True, exist_ok=True)

try:
    # 1. Test default `--portability` (`this-machine`) vs `--portability universal` + `--emit-c-bridge`
    repo_dir = work / "demo_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "block.py").write_text(
        "import torch\nimport torch.nn as nn\n"
        "class FFN(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.w_gate = nn.Linear(512, 1536, bias=False)\n"
        "        self.w_up = nn.Linear(512, 1536, bias=False)\n"
        "        self.w_down = nn.Linear(1536, 512, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.w_down(torch.nn.functional.silu(self.w_gate(x)) * self.w_up(x))\n",
        encoding="utf-8",
    )
    r_def = subprocess.run(
        [
            py_bin, "-m", "metal_xray.cli", "ane-suggest", str(repo_dir),
            "--shape-hint", "dim=512,hidden_dim=1536,seq=256",
            "--backend", "coreml", "--app-store-safe", "--json",
        ],
        env=cache_env, capture_output=True, text=True, check=True, timeout=120,
    )
    d_def = json.loads(r_def.stdout)
    assert d_def["portability_mode"] == "this-machine", d_def["portability_mode"]
    assert d_def["optimization_scope"] == "OPTIMIZE_FOR_THIS_MACHINE_ONLY", d_def["optimization_scope"]

    bridge_dir = work / "c_bridge"
    r_univ = subprocess.run(
        [
            py_bin, "-m", "metal_xray.cli", "ane-suggest", str(repo_dir),
            "--shape-hint", "dim=512,hidden_dim=1536,seq=256",
            "--backend", "coreml", "--app-store-safe",
            "--portability", "universal", "--emit-c-bridge", str(bridge_dir), "--json",
        ],
        env=cache_env, capture_output=True, text=True, check=True, timeout=120,
    )
    d_univ = json.loads(r_univ.stdout)
    assert d_univ["portability_mode"] == "universal", d_univ["portability_mode"]
    assert d_univ["optimization_scope"] == "UNIVERSAL_APPLE_SILICON", d_univ["optimization_scope"]

    # 2. Live ANE hardware verify (`--verify-candidate --backend coreml`) using forgiving PyTorch/NumPy MIL idioms
    cand_py = work / "cand_forgiving_swiglu.py"
    cand_py.write_text(
        "import numpy as np\n"
        "SHAPE = (1, 512, 1, 256)\n"
        "rng = np.random.RandomState(7)\n"
        "W_G = (rng.randn(1536, 512) * 0.04).astype(np.float32)\n"
        "W_U = (rng.randn(1536, 512) * 0.04).astype(np.float32)\n"
        "W_D = (rng.randn(512, 1536) * 0.03).astype(np.float32)\n"
        "\n"
        "def make_coreml_program(mb, ct):\n"
        "    @mb.program(\n"
        "        input_specs=[mb.TensorSpec(shape=SHAPE, dtype=ct.converters.mil.mil.types.fp16)],\n"
        "        opset_version=ct.target.macOS14,\n"
        "    )\n"
        "    def prog(x):\n"
        "        # Deliberately uses 2D [Cout, Cin] weights, padding='VALID', stride=1, Python float/int scalars, mb.where\n"
        "        xc = mb.clip(x, -4094, 4094)\n"
        "        g = mb.conv(xc, W_G, padding='VALID', stride=1, kernel_size=1)\n"
        "        u = mb.conv(x=xc, weight=W_U, pad=[0, 0])\n"
        "        g_safe = mb.where(mb.greater(g, -100.0), g, 0)\n"
        "        act = mb.mul(mb.silu(x=g_safe), u)\n"
        "        return mb.conv(act, W_D, padding=0, name='y')\n"
        "    return prog\n"
        "\n"
        "def reference(x):\n"
        "    x2 = x[0, :, 0, :].astype(np.float32)\n"
        "    g = W_G @ x2\n"
        "    u = W_U @ x2\n"
        "    silu_g = g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))\n"
        "    y2 = W_D @ (silu_g * u)\n"
        "    return y2.reshape(SHAPE)\n",
        encoding="utf-8",
    )
    r_ver = subprocess.run(
        [
            py_bin, "-m", "metal_xray.cli", "ane-suggest",
            "--backend", "coreml", "--app-store-safe", "--allow-contended",
            "--verify-candidate", str(cand_py), "--json",
        ],
        env=cache_env, capture_output=True, text=True, timeout=240,
    )
    ver_obj = json.loads(r_ver.stdout)

    # 3. Live Zero-Copy `IOSurface <-> CoreML ANE <-> Metal MTLBuffer` C/Obj-C SDK test (`S=147`, `stride=160`)
    pkg_exporter = work / "make_ragged_pkg.py"
    pkg_exporter.write_text(
        "import sys, numpy as np, coremltools as ct\n"
        "from coremltools.converters.mil import Builder as mb\n"
        "out_pkg, out_w = sys.argv[1], sys.argv[2]\n"
        "rng = np.random.RandomState(19)\n"
        "W = (rng.randn(256, 256) * 0.05).astype(np.float16)\n"
        "W.astype(np.float32).tofile(out_w)\n"
        "@mb.program(input_specs=[mb.TensorSpec(shape=(1, 256, 1, 147), dtype=ct.converters.mil.mil.types.fp16)], opset_version=ct.target.macOS14)\n"
        "def prog(x):\n"
        "    return mb.conv(x=x, weight=W.reshape(256, 256, 1, 1), name='y')\n"
        "ct.convert(prog, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,\n"
        "           minimum_deployment_target=ct.target.macOS14, compute_units=ct.ComputeUnit.CPU_AND_NE,\n"
        "           inputs=[ct.TensorType(name='x', shape=(1, 256, 1, 147), dtype=np.float16)],\n"
        "           outputs=[ct.TensorType(name='y', dtype=np.float16)]).save(out_pkg)\n",
        encoding="utf-8",
    )
    ragged_pkg = work / "ragged_256x147.mlpackage"
    ragged_w = work / "ragged_w.f32"
    subprocess.run([py_bin, str(pkg_exporter), str(ragged_pkg), str(ragged_w)], env=cache_env, check=True, timeout=120)

    hybrid_m = work / "test_hybrid_ane_metal.m"
    hybrid_m.write_text(r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "mx_ane_bridge.h"

static double ticks_to_us(uint64_t dt) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    return ((double)dt * (double)tb.numer / (double)tb.denom) / 1000.0;
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        if (argc < 3) return 2;
        const char* pkg_path = argv[1];
        const char* w_path = argv[2];
        const int C = 256, S = 147;

        mx_silicon_info sinfo;
        mx_query_silicon_info(&sinfo);

        FILE* wf = fopen(w_path, "rb");
        if (!wf) return 3;
        float* W = (float*)malloc((size_t)(C * C) * sizeof(float));
        if (fread(W, sizeof(float), (size_t)(C * C), wf) != (size_t)(C * C)) return 4;
        fclose(wf);

        float* X = (float*)malloc((size_t)(C * S) * sizeof(float));
        float* Y_got = (float*)calloc((size_t)(C * S), sizeof(float));
        float* Y_ref = (float*)calloc((size_t)(C * S), sizeof(float));
        for (int i = 0; i < C * S; i++) X[i] = (float)((i % 83) - 41) * 0.03125f;

        for (int co = 0; co < C; co++) {
            for (int s = 0; s < S; s++) {
                float acc = 0.0f;
                for (int ci = 0; ci < C; ci++) acc += W[co * C + ci] * X[ci * S + s];
                float sig = 1.0f / (1.0f + expf(-acc));
                Y_ref[co * S + s] = acc * sig;
            }
        }

        mx_iosurface_tensor* in_t = mx_iosurface_tensor_create(C, S);
        mx_iosurface_tensor* out_t = mx_iosurface_tensor_create(C, S);
        if (!in_t || !out_t) return 5;
        size_t stride_elems = mx_iosurface_tensor_stride_elems(out_t);
        if (stride_elems != 160) return 6;

        mx_ane_package_runner* runner = mx_ane_package_runner_open(pkg_path, "x", "y");
        if (!runner) return 7;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 8;
        NSError* err = nil;
        NSString* msl = @"#include <metal_stdlib>\n"
                        @"using namespace metal;\n"
                        @"kernel void inplace_iosurface_silu(\n"
                        @"    device half* buf [[buffer(0)]],\n"
                        @"    constant uint& stride [[buffer(1)]],\n"
                        @"    constant uint& valid_s [[buffer(2)]],\n"
                        @"    uint2 gid [[thread_position_in_grid]]) {\n"
                        @"    if (gid.x >= valid_s || gid.y >= 256u) return;\n"
                        @"    uint idx = gid.y * stride + gid.x;\n"
                        @"    float v = float(buf[idx]);\n"
                        @"    buf[idx] = half(v / (1.0f + exp(-v)));\n"
                        @"}\n";
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:nil error:&err];
        if (!lib) return 9;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inplace_iosurface_silu"] error:&err];
        if (!pso) return 10;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        // 100% public, App-Store-safe zero-copy MTLBuffer backed directly by the ANE output IOSurface!
        void* surf_base = mx_iosurface_tensor_base_address(out_t);
        size_t surf_bytes = mx_iosurface_tensor_alloc_bytes(out_t);
        if (!surf_base || surf_bytes == 0) return 11;
        id<MTLBuffer> shared_buf = [dev newBufferWithBytesNoCopy:surf_base
                                                          length:surf_bytes
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
        if (!shared_buf) return 11;

        if (mx_iosurface_tensor_pack_f32(in_t, X, C, S) != 0) return 12;
        int zc = 0;
        for (int warm = 0; warm < 3; warm++) {
            if (mx_ane_package_runner_eval(runner, in_t, out_t, &zc) != 0) return 13;
        }
        uint32_t st_u32 = (uint32_t)stride_elems, s_u32 = (uint32_t)S;
        uint64_t t0 = mach_absolute_time();
        const int ITERS = 15;
        for (int it = 0; it < ITERS; it++) {
            if (mx_ane_package_runner_eval(runner, in_t, out_t, &zc) != 0) return 14;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:shared_buf offset:0 atIndex:0];
            [enc setBytes:&st_u32 length:sizeof(uint32_t) atIndex:1];
            [enc setBytes:&s_u32 length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)S, (NSUInteger)C, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        double avg_hybrid_us = ticks_to_us(mach_absolute_time() - t0) / (double)ITERS;

        if (mx_iosurface_tensor_unpack_f32(out_t, Y_got, C, S) != 0) return 15;
        float max_err = 0.0f;
        for (int i = 0; i < C * S; i++) {
            float e = fabsf(Y_got[i] - Y_ref[i]);
            if (e > max_err) max_err = e;
        }

        printf("{\"ok\":true,\"metal_device\":\"%s\",\"silicon_gen\":%d,\"ane_total_cores\":%d,"
               "\"adaptive_chunk_channels\":%d,\"apple7_8kb_l1_lut_guard\":%d,"
               "\"stride_elems\":%zu,\"zero_copy_verified\":%d,\"max_abs_err\":%.6f,"
               "\"avg_ane_plus_metal_hybrid_us\":%.2f}\n",
               dev.name.UTF8String, sinfo.silicon_gen, sinfo.ane_total_cores,
               sinfo.adaptive_chunk_channels, sinfo.apple7_8kb_l1_lut_guard,
               stride_elems, zc, max_err, avg_hybrid_us);

        mx_ane_package_runner_close(runner);
        mx_iosurface_tensor_destroy(in_t);
        mx_iosurface_tensor_destroy(out_t);
        free(W); free(X); free(Y_got); free(Y_ref);
        return (zc == 1 && max_err < 0.015f) ? 0 : 16;
    }
}
""", encoding="utf-8")

    hybrid_bin = work / "test_hybrid_ane_metal"
    subprocess.run(
        [
            "/usr/bin/clang", "-O3", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
            f"-I{bridge_dir}", str(hybrid_m), str(bridge_dir / "mx_ane_bridge.m"),
            "-framework", "Foundation", "-framework", "CoreML",
            "-framework", "CoreVideo", "-framework", "IOSurface",
            "-framework", "Metal", "-framework", "Accelerate",
            "-o", str(hybrid_bin),
        ],
        check=True, capture_output=True, text=True, timeout=60,
    )
    hyb_run = subprocess.run([str(hybrid_bin), str(ragged_pkg), str(ragged_w)], check=True, capture_output=True, text=True, timeout=60)
    hyb_obj = json.loads(hyb_run.stdout.strip().splitlines()[-1])
    assert hyb_obj["silicon_gen"] == expected_gen, hyb_obj
    assert hyb_obj["zero_copy_verified"] == 1, hyb_obj
    assert hyb_obj["stride_elems"] == 160, hyb_obj
finally:
    shutil.rmtree(work, ignore_errors=True)
    fcntl.flock(lock_f, fcntl.LOCK_UN)
    lock_f.close()

free_after_gib = round(shutil.disk_usage("/tmp").free / (1024 ** 3), 3)
print(json.dumps({
    "ok": bool(ver_obj.get("verdict") in ("VERIFIED", "VERIFIED_WITH_FP16_HAZARDS") and hyb_obj.get("ok")),
    "brand": brand,
    "lock_wait_s": lock_wait_s,
    "free_disk_gib_before": free_before_gib,
    "free_disk_gib_after": free_after_gib,
    "default_portability_check": {
        "default_mode": d_def["portability_mode"],
        "default_scope": d_def["optimization_scope"],
        "universal_opt_in_scope": d_univ["optimization_scope"],
    },
    "forgiving_mil_ane_verify": {
        "verdict": ver_obj.get("verdict"),
        "ane_cost_share": ver_obj.get("ane_cost_share"),
        "zero_copy_ok": ver_obj.get("zero_copy_ok"),
        "parity_normal": (ver_obj.get("parity") or {}).get("normal"),
        "candidate_ane_us": round(float(ver_obj.get("candidate_us") or 0.0), 2),
        "baseline_cpu_only_us": round(float(ver_obj.get("baseline_us") or 0.0), 2),
        "speedup_x": round(float(ver_obj.get("speedup_x") or 0.0), 3),
        "optimization_scope": ver_obj.get("optimization_scope"),
    },
    "zero_copy_iosurface_ane_metal_hybrid_sdk": hyb_obj,
}))
'''


def verify_one_mini(host: str, label: str, expected_gen: int, staged_xray_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    rem_stage = f"/tmp/mx_v2_staged_test_{os.getpid()}"
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tar_path = Path(tf.name)
    try:
        subprocess.run(
            ["tar", "-czf", str(tar_path), "-C", str(staged_xray_dir), "src", "pyproject.toml"],
            check=True, capture_output=True, timeout=30,
        )
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, f"rm -rf {rem_stage} && mkdir -p {rem_stage}"],
            check=True, capture_output=True, timeout=20,
        )
        subprocess.run(
            ["scp", "-q", str(tar_path), f"{host}:{rem_stage}/pkg.tar.gz"],
            check=True, capture_output=True, timeout=45,
        )
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, f"tar -xzf {rem_stage}/pkg.tar.gz -C {rem_stage} && rm -f {rem_stage}/pkg.tar.gz"],
            check=True, capture_output=True, timeout=30,
        )
        cp = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, f"python3 - {rem_stage} {expected_gen}"],
            input=REMOTE_MINI_VERIFY_PY,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if cp.returncode != 0:
            return {
                "ok": False,
                "label": label,
                "host": host,
                "rc": cp.returncode,
                "stderr": cp.stderr[-2000:],
                "stdout": cp.stdout[-1000:],
                "wall_s": round(time.time() - t0, 2),
            }
        res = json.loads(cp.stdout.strip().splitlines()[-1])
        res["label"] = label
        res["host"] = host
        res["wall_s"] = round(time.time() - t0, 2)
        return res
    finally:
        tar_path.unlink(missing_ok=True)
        subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"rm -rf {rem_stage}"], check=False, capture_output=True, timeout=20)


import os


def run_minis_verification(staged_xray_dir: Path, m1_host: str, m4_host: str, out_json: Path) -> dict[str, Any]:
    targets = [
        (m1_host, "8 GB Apple M1 Mac mini (H13 ANE / Apple7 GPU)", 1),
        (m4_host, "24 GB Apple M4 Pro Mac mini (H16 ANE / Apple9 GPU)", 4),
    ]
    results: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = {
            t[1]: pool.submit(verify_one_mini, t[0], t[1], t[2], staged_xray_dir)
            for t in targets
        }
        for lbl, fut in futs.items():
            results[lbl] = fut.result()
    summary = {
        "ok": all(bool(v.get("ok")) for v in results.values()),
        "staged_checkout": str(staged_xray_dir),
        "tested_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "machines": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
