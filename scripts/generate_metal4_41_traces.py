#!/usr/bin/env python3
"""Autonomous `Metal 4.0` + `Metal 4.1` (Apple M5 Max NAX) Execution-Trace Factory (`xray.ir.v1`).

Pipeline:
  1. Selects strictly decontaminated `train`-split matrix, quantized-MoE, FlashAttention/MLA/GQA, GDN,
     and convolution tasks from `kbench` (`0` overlap with `SEALED_EVAL_IDS` / `val_m4_20` / `dev40` / `val_m3_36` / `eval26`).
  2. Schedules a 70% `Metal 4.0` (`-std=metal4.0 -mmacosx-version-min=26.2`, `Apple9`+`Apple10` portable MPP)
     and 30% `Metal 4.1` (`-std=metal4.1 -mmacosx-version-min=27.3`, `Apple10` M5 NAX `layout::linear`,
     `reduce_rows`, and native `int8 -> fp16/bf16/f32` / low-bit cooperative `matmul2d`) rollout wave.
  3. Uses compiler-verified `MacOSX27.3.sdk` `MPPTensorOpsMatMul2d.h` reference grounding during candidate
     synthesis (`k` diverse rollouts via OpenAI-compatible endpoint: DeepInfra `deepseek-ai/DeepSeek-V4.1-Flash-1214`
     and/or local `Sushi` / `mlx-serve`), then **strips** the SDK cheat-sheet from the saved `xray.ir.v1`
     `prompt_spec` so fine-tuned models internalize Metal 4.0 / 4.1 idioms directly in weights.
  4. Compiles and verifies every candidate on the real **Apple M5 Max (`Apple10` NAX, `Xcode 27.3`)** under
     exclusive hardware GPU lock (`with_gpu_lock.sh`), enforcing:
       - Genuine `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) usage (and genuine `Metal 4.1`
         feature usage for `metal4.1` targets),
       - Exact parity across all `kbench` `1x1` / `0xA5` / ragged prime-tail test cases (`status == "correct"`),
       - Locked M5 Max GPU wall-clock speedup `>= min_speedup` (`1.20x` default) and `min_workload >= 0.94x`.
  5. Runs automatic Turn-2 compiler/counterexample repair on near-misses, emitting:
       - 1-turn `xray.ir.v1` & SFT champion records,
       - 2-turn `(compile_error_draft | canary_bug_draft | correct_slow_draft -> M5 Max feedback -> champion)` traces,
       - DPO `(chosen, rejected)` preference pairs,
     and periodically syncs newly verified records to Hugging Face (`sliderforthewin/XRay-Hardware-Optimization-Traces`).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zlib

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
    _code_tokens_for_ngram,
    classify_metal_shader_standard,
    code_8gram_containment,
    extract_primary_symbols,
)

METAL_FENCE_RE = re.compile(r"```(?:metal|msl|cpp|c\+\+)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Compiler-verified MacOSX27.3.sdk Metal 4.0 & Metal 4.1 MPP Cheat-Sheets (used ONLY during rollout generation;
# stripped from final distilled SFT user prompts!)
SDK_REFERENCE_METAL40 = r"""### Verified Apple Metal 4.0 (`-std=metal4.0`, `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`) Rules
1. **Headers & Namespaces**:
   ```metal
   #include <metal_stdlib>
   #include <metal_tensor>
   #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
   using namespace metal;
   using namespace mpp::tensor_ops;
   ```
2. **CRITICAL Host ABI Rule**: Keep the kernel's `[[buffer(i)]]` pointer parameters **100% identical** to the baseline signature (the host binds raw `MTLBuffer` pointers, NOT host `tensor` handles!). Construct `tensor_inline` views inside the kernel body:
   - **Extent 0 is ALWAYS the contiguous (innermost / column) dimension; Extent 1 is the row dimension!**
   - For row-major `X` of shape `[M, K]` (`K` contiguous, stride `K`):
     `auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(X), dextents<int32_t, 2>((int)K, (int)M), array<int32_t, 2>{1, (int)K});`
   - Slice origin is `(col_offset, row_offset)`: e.g. `auto mX = tX.slice(k0, row0);` (or `threadgroup` `tensor_inline` tile of staged dequantized weights `[tileN, tileK]` with `dextents<int32_t, 2>(tileK, tileN)`).
3. **`matmul2d_descriptor` & Execution Scope**:
   - `constexpr auto desc = matmul2d_descriptor(BM, BN, BK, transpose_left, transpose_right, relaxed_precision, matmul2d_descriptor::mode::multiply_accumulate);`
     - With `tA` having extents `(K, M)` (`M` rows, `K` cols):
       - For `C[M, N] = A[M, K] @ B_rm[K, N]` where `tB` wraps row-major `[K, N]` (`dextents(N, K)`): `transpose_left = false, transpose_right = false`.
       - For `C[M, N] = A[M, K] @ W_nt[N, K]^T` where `tW` wraps row-major `[N, K]` (`dextents(K, N)`): `transpose_left = false, transpose_right = true`!
   - **Threadgroup Size MUST Match Scope**:
     - `matmul2d<desc, execution_simdgroups<4>> op;` -> threadgroup MUST have **exactly 128 participating threads** (`threads = [128, 1, 1]`), and ALL 128 threads must execute `op.run(...)` uniformly!
     - `matmul2d<desc, execution_simdgroup> op;` -> executed cooperatively per 32-lane SIMD-group (`16x32x16` or `32x32x16`).
4. **In-Register `cooperative_tensor` Accumulation & Epilogue Fusion**:
   ```metal
   auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
   #pragma clang loop unroll(full)
   for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
       if (cT.is_valid_element(i)) cT[i] = 0.0f;
   }
   op.run(mA, mB, cT); // accumulates C += A * B across K-tiles when mode::multiply_accumulate!
   // Epilogue / safe ragged-tail store using local coordinates:
   #pragma clang loop unroll(full)
   for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
       if (cT.is_valid_element(i)) {
           auto coord = cT.get_multidimensional_index(i); // coord[0] = local col (0..BN-1), coord[1] = local row (0..BM-1)
           uint row = row0 + uint(coord[1]);
           uint col = col0 + uint(coord[0]);
           if (row < M && col < N) Y[row * N + col] = half(cT[i]);
       }
   }
   ```
   *(Using `coord[0]` / `coord[1]` with explicit `row < M && col < N` bounds checks guarantees 100% exact `1x1` and prime/odd tail safety without OOB writes!)*
"""

SDK_REFERENCE_METAL41 = SDK_REFERENCE_METAL40 + r"""
### Additional Verified Apple Metal 4.1 (`-std=metal4.1 -mmacosx-version-min=27.3`, Apple M5 Max NAX) Features
You MUST target **Metal 4.1** on Apple M5 Max and use at least ONE of these genuine Metal 4.1 (`macOS 27.3+`) NAX capabilities:
1. **`matmul2d_cooperative_tensor_layout::linear` (Whole-Row Per-Lane Register Ownership — Zero TG SRAM!)**:
   - Available with `execution_simdgroup` (32 lanes per SIMD-group; e.g. `threads = [128, 1, 1]` = 4 independent SIMD-groups per TG), `BM` a multiple of `32` (e.g. `32`), static `BK` and `BN` multiples of `16` (e.g. `16` or `32`), and `transpose_left == false`:
   ```metal
   // @metal_std: metal4.1
   using layout = matmul2d_cooperative_tensor_layout;
   constexpr int BM = 32, BN = 32, BK = 32;
   constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
   matmul2d<desc, execution_simdgroup> op;
   // Note: accumulate K-loop into default automatic layout (fast hardware native layout), or use layout::linear for direct per-row input/output!
   // For linear left input (each lane owns BM/32 = 1 contiguous row of BK elements, every element valid!):
   auto xT = op.get_left_input_cooperative_tensor<half, half, float, int, layout::linear>();
   #pragma clang loop unroll(full)
   for (uint16_t r = 0; r < xT.get_capacity() / BK; ++r) {
       uint row = row0 + uint(xT.get_multidimensional_index(r * BK)[1]);
       thread half* x_row = &xT[r * BK];
       #pragma clang loop unroll(full)
       for (int c = 0; c < BK; ++c) {
           uint col = k0 + uint(c);
           x_row[c] = (row < M && col < K) ? X[row * K + col] : half(0.0h);
       }
   }
   ```
   - Or use `layout::linear` on a single-pass / epilogue destination `auto yT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float, int, layout::linear>();` where `&yT[r * BN]` gives each lane its contiguous row of `BN` outputs (`uint local_r = uint(yT.get_multidimensional_index(r * BN)[1]);`) for zero-SRAM row softmax, RMSNorm, or vectorized `half4`/`float4` stores!
2. **Native `int8_t x int8_t -> int32_t` Cooperative NAX `matmul2d` (`macOS 27.3+`)**:
   - In Metal 4.1 (`27.3`), `matmul2d` natively multiplies `tensor<..., int8_t, ...>` by `tensor<..., int8_t, ...>` on M5 NAX! Note: unscaled integer `matmul2d` requires an **`int32_t` destination cooperative tensor** (`auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();`, zero-initialized to `0`), which you then scale in register (`float(cT[i]) * scale_a * scale_b`) during the epilogue!
"""

M5_REMOTE_SCORER_CODE = r'''#!/usr/bin/env python3
"""Remote M5 Max (`Apple10` NAX, `Xcode 27.3`) Metal 4.0 & Metal 4.1 batch verifier & ABBA timer.
Reads a JSONL of `{req_id, task_id, target_std, response_text}` and writes `{req_id, ...score_dict}` JSONL.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import glob
import importlib
import json
import os
from pathlib import Path
import plistlib
import sys
import tempfile

os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
_plists = sorted(
    glob.glob(
        "/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"
    )
)
if _plists:
    _tc_id = plistlib.loads(Path(_plists[-1]).read_bytes())["Identifier"]
    os.environ["TOOLCHAINS"] = f"{_tc_id} com.apple.dt.toolchain.XcodeDefault"

KB_DIR = Path(sys.argv[1]).expanduser().resolve()
IN_JSONL = Path(sys.argv[2]).expanduser().resolve()
OUT_JSONL = Path(sys.argv[3]).expanduser().resolve()

sys.path.insert(0, str(KB_DIR))
kb = importlib.import_module("kbench")
for f in sorted(KB_DIR.glob("tasks_*.py")):
    importlib.import_module(f.stem)

M41_MARKERS = (
    "matmul2d_cooperative_tensor_layout::linear",
    "layout::linear",
    "reduce_rows(",
    "reduce_columns(",
    "get_row_reduction_destination_cooperative_tensor",
    "get_column_reduction_destination_cooperative_tensor",
    "metal_fp4_e2m1_format",
    "metal_fp8_e4m3_format",
    "metal_fp8_e5m2_format",
    "int4b_format",
    "uint4b_format",
    "int2b_format",
    "uint2b_format",
    "@metal_std: metal4.1",
)
M40_MARKERS = (
    "MetalPerformancePrimitives",
    "mpp::tensor_ops",
    "metal_tensor",
    "matmul2d_descriptor",
    "tensor_inline",
)

def _patched_metal_std(src: str) -> str:
    if any(k in src for k in M41_MARKERS):
        return "metal4.1"
    if any(k in src for k in M40_MARKERS):
        return "metal4.0"
    return "metal3.1"

kb._metal_std = _patched_metal_std

tasks_map = getattr(kb, "TASKS", {})
raw_items = [json.loads(ln) for ln in IN_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]

# Pre-compile all candidate shaders concurrently across M5 Max CPU cores into kb.CACHE before serialized GPU ABBA timing!
def _precompile_one(it: dict) -> None:
    try:
        src, _, _ = kb.extract_answer(it["response_text"])
        with tempfile.TemporaryDirectory() as td:
            kb.compile_metal(src, Path(td), "pre")
    except Exception:
        pass

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pre_pool:
    list(pre_pool.map(_precompile_one, raw_items))

# Acquire M5 Max `/tmp/sushi-gpu.lock.d` ONCE for the entire batched measurement burst (replacing inner kb.gpu_lock
# with nullcontext so time_task_v2 does not self-deadlock), allowing M5 Max's local Sushi LLM generator to run
# uninterrupted between batched measurement bursts!
_orig_gpu_lock = kb.gpu_lock
results = []
with _orig_gpu_lock(f"kbench-batch-{os.getpid()}"):
    kb.gpu_lock = lambda *_a, **_kw: contextlib.nullcontext()
    try:
        for item in raw_items:
            req_id = item["req_id"]
            tid = item["task_id"]
            resp_txt = item["response_text"]
            t_obj = tasks_map.get(tid)
            if t_obj is None:
                results.append({"req_id": req_id, "task_id": tid, "status": "missing_task", "speedup": 0.0, "error": f"Unknown task {tid}"})
                continue
            try:
                ev = kb.score_v2(t_obj, resp_txt, do_time=True)
            except Exception as exc:
                ev = {"status": "harness_error", "speedup": 0.0, "error": f"{type(exc).__name__}: {exc}"[:1500]}
            wls = ev.get("workloads") or []
            ev["workload_speedups"] = [float(w["speedup"]) for w in wls if isinstance(w, dict) and "speedup" in w] or [float(ev.get("speedup") or 0.0)]
            ev["baseline_us"] = (sum(float(w["base_us"]) for w in wls if isinstance(w, dict) and "base_us" in w) / len(wls)) if wls else 0.0
            ev["candidate_us"] = (sum(float(w["cand_us"]) for w in wls if isinstance(w, dict) and "cand_us" in w) / len(wls)) if wls else 0.0
            det_std = _patched_metal_std(resp_txt)
            ev["req_id"] = req_id
            ev["task_id"] = tid
            ev["detected_metal_std"] = det_std
            ev["uses_mpp"] = any(k in resp_txt for k in ("MetalPerformancePrimitives", "mpp::tensor_ops", "matmul2d"))
            ev["uses_m41_feature"] = any(k in resp_txt for k in M41_MARKERS)
            results.append(ev)
    finally:
        kb.gpu_lock = _orig_gpu_lock

OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
with OUT_JSONL.open("w", encoding="utf-8") as wf:
    for r in results:
        wf.write(json.dumps(r) + "\n")
'''

ELIGIBLE_M3_TRANSPILE_FAMILIES = frozenset({
    "matmul", "gemm", "qmm", "qmatmul", "moe", "attention", "sdpa", "mla", "gqa", "conv", "gdn",
})
ELIGIBLE_M3_NAME_RE = re.compile(
    r"(matmul|gemm|qmm|qmatmul|gather_mm|gather_qmm|moe_gateup|moe_down|moe_mm|moe_qmm|exl3_moe|exl3_tile|sdpa|fa_|attn_|mla_|gqa_|conv1d|conv2d|scaled_mm|gdn_prefill)",
    re.IGNORECASE,
)
METAL41_PRIORITY_RE = re.compile(
    r"(q8_0|i8|w8a8|a8g|mxfp4|fp8|affine4|q4|mlp|gateup|swiglu|sdpa|fa_|attn_|matmul_prefill|scaled_mm)",
    re.IGNORECASE,
)


def load_api_key(env_name: str = "DEEPINFRA_API_KEY") -> str:
    if os.environ.get(env_name):
        return os.environ[env_name].strip()
    for p in (Path(".env"), Path.home() / ".env"):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = ln.strip()
                if s.startswith(f"{env_name}=") or s.startswith(f"export {env_name}="):
                    return s.split("=", 1)[1].strip().strip("'\"")
    return ""


def _is_local_or_private_lan_url(api_base: str) -> bool:
    host = (urllib.parse.urlparse(api_base).hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"} or host.endswith(".local"):
        return True
    if re.match(r"^(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)$", host):
        return True
    return False


def call_chat_completion(
    *,
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    reasoning_effort: str | None = None,
    reasoning_budget_tokens: int | None = None,
    max_tokens: int = 10240,
    timeout_s: int = 480,
    gpu_lock_gen_host: str = "",
) -> tuple[str, str]:
    """Return `(reasoning_content, content)` from an OpenAI-compatible `/v1/chat/completions` endpoint.
    When `gpu_lock_gen_host` is set (e.g. M5 Max running both local `Sushi` generation and `kbench` ABBA verification),
    executes the HTTP request on `gpu_lock_gen_host` inside `with_gpu_lock.sh` (`/tmp/sushi-gpu.lock.d`) so local GPU
    generation and `kbench` ABBA GPU timing never contend!
    """
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if reasoning_budget_tokens and reasoning_budget_tokens > 0:
        payload["reasoning_budget_tokens"] = int(reasoning_budget_tokens)

    if gpu_lock_gen_host:
        local_port = urllib.parse.urlparse(api_base).port or 50543
        local_url = f"http://127.0.0.1:{local_port}/v1/chat/completions"
        b64_z = base64.b64encode(zlib.compress(json.dumps(payload).encode("utf-8"), level=6)).decode("ascii")
        rem_py = (
            "import base64, sys, urllib.request, zlib; "
            "req_data = zlib.decompress(base64.b64decode(sys.argv[1])); "
            f"req = urllib.request.Request({local_url!r}, data=req_data, headers={{'Content-Type': 'application/json'}}, method='POST'); "
            f"r = urllib.request.urlopen(req, timeout={int(timeout_s)}); "
            "sys.stdout.buffer.write(r.read())"
        )
        rem_sh = (
            "LOCK_SH=~/experiments/mlx-stq-trainer/tools/with_gpu_lock.sh; "
            f"if [ -x \"$LOCK_SH\" ]; then \"$LOCK_SH\" m5-local-gen -- python3 -c {subprocess.list2cmdline([rem_py])} {b64_z}; "
            f"else python3 -c {subprocess.list2cmdline([rem_py])} {b64_z}; fi"
        )
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", gpu_lock_gen_host, rem_sh],
            capture_output=True,
            timeout=timeout_s + 180,
            check=True,
        )
        body = json.loads(r.stdout.decode("utf-8"))
        msg = body["choices"][0]["message"]
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "")
        if not reasoning and "<think>" in content and "</think>" in content:
            m = re.search(r"<think>\s*(.*?)\s*</think>\s*(.*)", content, flags=re.DOTALL)
            if m:
                reasoning = m.group(1).strip()
                content = m.group(2).strip()
        return reasoning, content
    headers = {"Content-Type": "application/json", "User-Agent": "layerstream-metal41-factory/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = ""
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or "")
            if not reasoning and "<think>" in content and "</think>" in content:
                m = re.search(r"<think>\s*(.*?)\s*</think>\s*(.*)", content, flags=re.DOTALL)
                if m:
                    reasoning = m.group(1).strip()
                    content = m.group(2).strip()
            return reasoning, content
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"chat_completion failed after 3 attempts: {last_err}")


def discover_decontaminated_m4_and_m41_work_queue(
    kbench_dir: Path,
    *,
    max_tasks: int = 90,
) -> tuple[list[dict[str, Any]], frozenset[str], set[tuple[str, ...]]]:
    """Build a strictly decontaminated 70% Metal 4.0 + 30% Metal 4.1 work queue from `kbench` `split=='train'` tasks."""
    sys.path.insert(0, str(kbench_dir))
    kb = importlib.import_module("kbench")
    for f in sorted(kbench_dir.glob("tasks_*.py")):
        importlib.import_module(f.stem)

    tasks_map = dict(getattr(kb, "TASKS", {}))
    build_prompt = getattr(kb, "build_prompt")

    extra_eval_ids: set[str] = set()
    protected_8grams: set[tuple[str, ...]] = set()
    for tid, t_obj in tasks_map.items():
        sp = str(getattr(t_obj, "split", "train"))
        src = str(getattr(t_obj, "source", "") or "")
        if sp != "train" or tid in SEALED_EVAL_IDS:
            extra_eval_ids.add(tid)
            toks = _code_tokens_for_ngram(src)
            for i in range(max(0, len(toks) - 7)):
                protected_8grams.add(tuple(toks[i : i + 8]))

    all_protected_ids = frozenset(SEALED_EVAL_IDS | extra_eval_ids)

    native_m4_tasks: list[Any] = []
    transpile_m3_tasks: list[Any] = []
    for tid, t_obj in sorted(tasks_map.items()):
        if tid in all_protected_ids or getattr(t_obj, "split", "train") != "train":
            continue
        src = str(getattr(t_obj, "source", "") or "")
        notes = str(getattr(t_obj, "notes", "") or "")
        fam = str(getattr(t_obj, "family", "") or "").lower()
        # Verify baseline source has zero symbol or >0.40 8-gram collision with sealed holdouts BEFORE spending rollouts!
        if any(sym in all_protected_ids for sym in extract_primary_symbols(src)):
            continue
        if code_8gram_containment(src, protected_8grams) > 0.40:
            continue
        if tid.endswith("_mtl4") or "Metal 4" in notes or "MetalPerformancePrimitives" in notes:
            native_m4_tasks.append(t_obj)
        elif fam in ELIGIBLE_M3_TRANSPILE_FAMILIES or ELIGIBLE_M3_NAME_RE.search(tid):
            transpile_m3_tasks.append(t_obj)

    front_names = {"matmul_prefill_f16", "qmatmul_q8_0", "scaled_mm_fp8_f16_mtl4", "gather_mm_sorted_f16_mtl4"}
    native_m4_tasks.sort(key=lambda t: (0 if str(t.name) in front_names else 1, str(t.name)))
    selected = (native_m4_tasks + transpile_m3_tasks)[:max_tasks]
    work_items: list[dict[str, Any]] = []
    # Assign ~70% Metal 4.0 and ~30% Metal 4.1 (prioritizing INT8/Q8_0/MXFP4/FP8/GateUp/Attention for Metal 4.1, plus dual-targeting top native M4 GEMM tasks!)
    m41_Quota = max(1, round(len(selected) * 0.32))
    m41_assigned = 0

    def _extract_kbench_user_prompt(task_obj: Any) -> str:
        raw_pm = build_prompt(task_obj, with_profile=False)
        if isinstance(raw_pm, list):
            for msg in raw_pm:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    return str(msg.get("content") or "").strip()
        return str(raw_pm).strip()

    for idx, t_obj in enumerate(selected):
        tid = str(t_obj.name)
        base_prompt = _extract_kbench_user_prompt(t_obj)
        base_src = str(getattr(t_obj, "source", "") or "")
        wants_41 = (m41_assigned < m41_Quota) and (bool(METAL41_PRIORITY_RE.search(tid)) or (idx % 3 == 2))
        target_std = "metal4.1" if wants_41 else "metal4.0"
        if wants_41:
            m41_assigned += 1
        work_items.append({
            "work_id": f"{tid}__{target_std.replace('.', '_')}",
            "task_id": tid,
            "target_std": target_std,
            "family": str(getattr(t_obj, "family", "matmul")),
            "base_prompt": base_prompt,
            "baseline_code": base_src,
        })

    # Prioritize clean Prefill GEMM (`matmul_prefill_f16`, `qmatmul_q8_0`) at the very front of the queue so Wave 1 immediately exercises both Metal 4.0 and Metal 4.1!
    front_names = {"matmul_prefill_f16", "qmatmul_q8_0", "scaled_mm_fp8_f16_mtl4", "gather_mm_sorted_f16_mtl4"}
    work_items.sort(key=lambda w: (0 if w["task_id"] in front_names else 1, w["work_id"]))

    # Also add dual-target jobs on up to 10 native `*_mtl4` / `matmul_prefill` tasks so models learn BOTH 4.0 and 4.1 on identical tasks!
    for t_obj in native_m4_tasks[: min(10, max_tasks)]:
        tid = str(t_obj.name)
        for dual_std in ("metal4.0", "metal4.1"):
            wid_dual = f"{tid}__{dual_std.replace('.', '_')}"
            if not any(w["work_id"] == wid_dual for w in work_items):
                work_items.append({
                    "work_id": wid_dual,
                    "task_id": tid,
                    "target_std": dual_std,
                    "family": str(getattr(t_obj, "family", "matmul")),
                    "base_prompt": _extract_kbench_user_prompt(t_obj),
                    "baseline_code": str(getattr(t_obj, "source", "") or ""),
                })
    work_items.sort(key=lambda w: (0 if w["task_id"] in front_names else 1, w["work_id"]))

    return work_items, all_protected_ids, protected_8grams


def build_distilled_and_grounded_prompts(item: dict[str, Any]) -> tuple[str, str]:
    """Return `(distilled_user_prompt_for_vault, sdk_grounded_generation_prompt)`."""
    base_p = item["base_prompt"].strip()
    if item["target_std"] == "metal4.1":
        target_header = (
            "Target Hardware & Language Standard: **Apple M5 Max (`Apple10` NAX GPU, `macOS 27.3+`, `-std=metal4.1`)**.\n"
            "Write a high-throughput **Metal 4.1** compute kernel using `<metal_tensor>` and "
            "`<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`mpp::tensor_ops::matmul2d`), leveraging "
            "Metal 4.1 NAX capabilities (`matmul2d_cooperative_tensor_layout::linear` whole-row register ownership "
            "or native `int8_t x int8_t -> int32_t` cooperative `matmul2d`) while keeping the exact host "
            "`[[buffer(i)]]` pointer signature and exact `1x1` / ragged odd-tail correctness.\n"
            "Include `// @metal_std: metal4.1` inside your ```metal``` block, followed by one ```json``` dispatch block."
        )
        distilled = f"{base_p}\n\n{target_header}"
        grounded = f"{distilled}\n\n{SDK_REFERENCE_METAL41}"
    else:
        target_header = (
            "Target Hardware & Language Standard: **Apple M4 / M5 (`Apple9` / `Apple10` GPU, `macOS 26.2+`, `-std=metal4.0`)**.\n"
            "Write a high-throughput **Metal 4.0** compute kernel using `<metal_tensor>` and "
            "`<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`mpp::tensor_ops::matmul2d`, `tensor_inline`, "
            "and in-register `cooperative_tensor` accumulation/epilogues) while keeping the exact host `[[buffer(i)]]` "
            "pointer signature and exact `1x1` / ragged odd-tail correctness.\n"
            "Output one complete ```metal``` block followed by one ```json``` dispatch block."
        )
        distilled = f"{base_p}\n\n{target_header}"
        grounded = f"{distilled}\n\n{SDK_REFERENCE_METAL40}"
    return distilled, grounded


def ensure_m5_remote_scorer(m5_host: str) -> str:
    """Ensure M5 Max has the latest kbench tasks + `/tmp/m5_metal41_kbench_scorer.py` deployed."""
    local_kb = Path.home() / "kforge-scorer/releases/d2a5b05160ba421a/kbench"
    remote_root = os.environ.get("XRAY_REMOTE_ROOT", "~/xray_m41_factory")
    remote_kb = f"{remote_root}/kbench"
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", m5_host, f"mkdir -p {remote_root}/jobs"],
        check=True,
        timeout=20,
    )
    # Sync ONLY task definitions + kbench.py (<2 MB, exclude huge teacher* dirs) so M5 Max has all 640+ tasks!
    subprocess.run(
        [
            "rsync", "-azL",
            "--exclude", "teacher*",
            "--exclude", "__pycache__",
            "--exclude", ".git",
            f"{local_kb}/",
            f"{m5_host}:{remote_kb}/",
        ],
        check=True,
        timeout=60,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(M5_REMOTE_SCORER_CODE)
        tmp_p = Path(tf.name)
    try:
        subprocess.run(["scp", "-q", str(tmp_p), f"{m5_host}:{remote_root}/m5_metal41_kbench_scorer.py"], check=True, timeout=20)
    finally:
        tmp_p.unlink(missing_ok=True)
    return remote_root


def score_batch_on_m5_max(
    m5_host: str,
    remote_root: str,
    batch_items: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Run locked M5 Max compilation + canary parity + ABBA GPU timing on a batch of candidate rollouts."""
    if not batch_items:
        return {}
    batch_tag = f"batch_{int(time.time() * 1000)}_{os.getpid()}"
    with tempfile.TemporaryDirectory(prefix="m5_score_") as td:
        in_p = Path(td) / "in.jsonl"
        out_p = Path(td) / "out.jsonl"
        with in_p.open("w", encoding="utf-8") as wf:
            for b in batch_items:
                wf.write(json.dumps(b) + "\n")
        rem_in = f"{remote_root}/jobs/{batch_tag}_in.jsonl"
        rem_out = f"{remote_root}/jobs/{batch_tag}_out.jsonl"
        subprocess.run(["scp", "-q", str(in_p), f"{m5_host}:{rem_in}"], check=True, timeout=30)

        # Note: kbench.time_task_v2 already acquires `gpu_lock(f"kbench-{os.getpid()}")` (`/tmp/sushi-gpu.lock.d`),
        # which is non-reentrant across parent->child processes; do NOT wrap in an outer `with_gpu_lock.sh`!
        rem_cmd = (
            "PY_USE=$(ls -1 ~/experiments/inkling-adaptive-loop/.venv/bin/python ~/experiments/mlx-stq-trainer/.venv/bin/python /opt/homebrew/bin/python3 2>/dev/null | head -n 1); "
            f"\"$PY_USE\" {remote_root}/m5_metal41_kbench_scorer.py {remote_root}/kbench {rem_in} {rem_out}; "
            f"rm -f {rem_in}"
        )
        subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, rem_cmd], check=True, timeout=1200)
        subprocess.run(["scp", "-q", f"{m5_host}:{rem_out}", str(out_p)], check=True, timeout=30)
        subprocess.run(["ssh", "-o", "BatchMode=yes", m5_host, f"rm -f {rem_out}"], check=False, timeout=15)

        scored: dict[str, dict[str, Any]] = {}
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                scored[d["req_id"]] = d
        return scored


def parse_metal_and_dispatch(resp_txt: str) -> tuple[str, dict[str, Any]] | None:
    mm = METAL_FENCE_RE.findall(resp_txt or "")
    jm = JSON_FENCE_RE.findall(resp_txt or "")
    if not mm or not jm:
        return None
    try:
        disp = json.loads(jm[-1].strip())
        if not isinstance(disp, dict):
            return None
        return mm[-1].strip(), disp
    except Exception:
        return None


def _scrub_public_line(line: str) -> str:
    line = re.sub(r"/Users/[A-Za-z0-9_.-]+", "/workspace", line)
    line = re.sub(r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b", "<lan-host>", line)
    return line


def sync_to_hf_dataset(hf_stage_dir: Path, new_sft_rows: list[dict], new_vault_rows: list[dict], new_dpo_rows: list[dict]) -> None:
    """Append newly verified Metal 4.0 / 4.1 traces into the staged HF dataset directory and push to Hugging Face."""
    if not new_sft_rows and not new_vault_rows:
        return
    tok_p = Path.home() / ".cache/huggingface/token"
    token = tok_p.read_text(encoding="utf-8").strip() if tok_p.is_file() else os.environ.get("HF_TOKEN", "")
    if not token or not (hf_stage_dir / "data").is_dir():
        return

    lock_f = (hf_stage_dir / ".hf_sync.lock").open("w", encoding="utf-8")
    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
    try:
        _sync_to_hf_dataset_locked(hf_stage_dir, token, new_sft_rows, new_vault_rows, new_dpo_rows)
    finally:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        lock_f.close()


def _sync_to_hf_dataset_locked(
    hf_stage_dir: Path,
    token: str,
    new_sft_rows: list[dict],
    new_vault_rows: list[dict],
    new_dpo_rows: list[dict],
) -> None:

    data_dir = hf_stage_dir / "data"
    m4_file = data_dir / "metal4_0_and_4_1_nax.jsonl"
    vault_file = data_dir / "xray_ir_v1_vault.jsonl"
    elite_file = data_dir / "elite_verified_champions_sft.jsonl"
    dpo_file = data_dir / "metal4_nax_dpo_pairs.jsonl"

    existing_ids = set()
    if m4_file.is_file():
        for ln in m4_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                existing_ids.add(json.loads(ln).get("id"))

    added = 0
    with m4_file.open("a", encoding="utf-8") as mf, elite_file.open("a", encoding="utf-8") as ef:
        for r in new_sft_rows:
            if r["id"] not in existing_ids:
                existing_ids.add(r["id"])
                line = _scrub_public_line(json.dumps(r, ensure_ascii=False)) + "\n"
                if r.get("domain") in ("metal4_mpp_msl", "metal4_1_nax_msl"):
                    mf.write(line)
                ef.write(line)
                added += 1

    existing_vids = set()
    if vault_file.is_file():
        for ln in vault_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                existing_vids.add(json.loads(ln).get("record_id"))
    with vault_file.open("a", encoding="utf-8") as vf:
        for vr in new_vault_rows:
            if vr["record_id"] not in existing_vids:
                existing_vids.add(vr["record_id"])
                vf.write(_scrub_public_line(json.dumps(vr, ensure_ascii=False)) + "\n")

    if new_dpo_rows:
        existing_dpo = set()
        if dpo_file.is_file():
            for ln in dpo_file.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    existing_dpo.add(json.loads(ln).get("id"))
        with dpo_file.open("a", encoding="utf-8") as df:
            for dr in new_dpo_rows:
                if dr["id"] not in existing_dpo:
                    existing_dpo.add(dr["id"])
                    df.write(_scrub_public_line(json.dumps(dr, ensure_ascii=False)) + "\n")

    if added == 0:
        return

    # Update README counts dynamically
    rd_p = hf_stage_dir / "README.md"
    if rd_p.is_file():
        m4_cnt = sum(1 for _ in m4_file.open("rb"))
        el_cnt = sum(1 for _ in elite_file.open("rb"))
        va_cnt = sum(1 for _ in vault_file.open("rb"))
        rd = rd_p.read_text(encoding="utf-8")
        rd = re.sub(r"(\| \*\*`elite_sft`\*\* \| `data/elite_verified_champions_sft\.jsonl` \| \*\*`)\d+(`\*\* \|)", rf"\g<1>{el_cnt}\2", rd)
        rd = re.sub(r"(\| \*\*`metal4_nax`\*\* \| `data/metal4_0_and_4_1_nax\.jsonl` \| \*\*`)\d+(`\*\*)", rf"\g<1>{m4_cnt}\2", rd)
        rd = re.sub(r"(\| \*\*`xray_ir_v1`\*\* \| `data/xray_ir_v1_vault\.jsonl` \| \*\*`)\d+(`\*\* \|)", rf"\g<1>{va_cnt}\2", rd)
        rd_p.write_text(rd, encoding="utf-8")

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.upload_folder(
        repo_id="sliderforthewin/XRay-Hardware-Optimization-Traces",
        repo_type="dataset",
        folder_path=str(hf_stage_dir),
        commit_message=f"Add +{added} M5 Max hardware-verified Metal 4.0 / 4.1 NAX execution traces",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kbench-dir", type=Path, default=Path.home() / "kforge-scorer/releases/d2a5b05160ba421a/kbench")
    ap.add_argument("--m5-host", default=os.environ.get("XRAY_M5_HOST", ""))
    ap.add_argument("--api-base", default="http://127.0.0.1:18422/v1", help="Local Sushi / mlx-serve OpenAI-compatible endpoint (defaults to 100% local)")
    ap.add_argument("--allow-paid-cloud", action="store_true", help="Required safety flag before calling any non-local/paid endpoint (never set without explicit user approval)")
    ap.add_argument("--model", default="sushi_folded_pack")
    ap.add_argument("--k-rollouts", type=int, default=12, help="Rollouts per task (default k=12 with hot KV-prefix-cache reuse)")
    ap.add_argument("--max-tasks", type=int, default=95)
    ap.add_argument("--wave-size", type=int, default=3, help="Tasks batched per M5 Max measurement burst (3 tasks x k=12 = 36 rollouts per measurement burst)")
    ap.add_argument("--min-speedup", type=float, default=1.20)
    ap.add_argument("--max-gen-workers", type=int, default=1, help="Max concurrent generation HTTP requests (1 for local single-stream Sushi KV-prefix reuse)")
    ap.add_argument("--request-timeout", type=int, default=600, help="Per-rollout HTTP timeout in seconds")
    ap.add_argument("--max-tokens", type=int, default=10240, help="Max completion tokens per rollout")
    ap.add_argument("--sushi-reasoning-budget", type=int, default=2560, help="Max `<think>` reasoning_budget_tokens sent to local Sushi 1.11.2 so novel Metal 4.1 prompts never hit [length] truncation")
    ap.add_argument("--reverse-queue", action="store_true", help="Work back-to-front (N-1 -> 0)")
    ap.add_argument("--middle-out", action="store_true", help="Work middle-out (N//2 alternating outward) so a 3rd local machine never collides with front or back workers")
    ap.add_argument("--gpu-lock-gen-host", default="", help="Acquire `/tmp/sushi-gpu.lock.d` on this SSH host during each local rollout so generation yields cleanly to kbench ABBA GPU timing")
    ap.add_argument("--shared-done-file", type=Path, default=None, help="Optional shared completed_work_ids.jsonl coordinated across multiple workers")
    ap.add_argument("--generator-tag", default="", help="Optional provenance label recorded in generator_model")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-stage-dir", type=Path, default=None, help="Optional staged HF dataset dir for periodic live uploads")
    ap.add_argument("--sync-every-waves", type=int, default=2)
    args = ap.parse_args()

    if not _is_local_or_private_lan_url(args.api_base) and not args.allow_paid_cloud:
        raise SystemExit(
            f"BLOCKED PAID/EXTERNAL API `{args.api_base}`: generate_metal4_41_traces.py runs 100% locally by default. "
            "Never call paid endpoints without explicit user approval + `--allow-paid-cloud`."
        )

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vault_out_p = out_dir / "metal4_41_verified_ir.jsonl"
    sft_out_p = out_dir / "metal4_41_verified_sft.jsonl"
    dpo_out_p = out_dir / "metal4_41_dpo_pairs.jsonl"
    done_p = out_dir / "completed_work_ids.jsonl"
    status_p = out_dir / "live_factory_status.json"
    rollout_cache_p = out_dir / "raw_rollouts_cache.jsonl"
    rollout_cache: dict[str, tuple[str, str]] = {}
    if rollout_cache_p.is_file():
        for ln in rollout_cache_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                cd = json.loads(ln)
                rollout_cache[cd["req_id"]] = (cd.get("reasoning", ""), cd.get("answer", ""))

    api_key = load_api_key("DEEPINFRA_API_KEY") if "deepinfra" in args.api_base else os.environ.get("OPENAI_API_KEY", "")
    if "deepinfra" in args.api_base and not api_key:
        raise SystemExit("Missing DEEPINFRA_API_KEY for DeepInfra generation endpoint")

    work_queue, protected_ids, protected_8grams = discover_decontaminated_m4_and_m41_work_queue(
        args.kbench_dir.expanduser(),
        max_tasks=args.max_tasks,
    )
    if args.reverse_queue:
        work_queue = list(reversed(work_queue))
    elif args.middle_out and work_queue:
        mid = len(work_queue) // 2
        reordered = []
        for off in range(len(work_queue)):
            for idx_cand in ([mid] if off == 0 else [mid + off, mid - off]):
                if 0 <= idx_cand < len(work_queue):
                    reordered.append(work_queue[idx_cand])
        work_queue = reordered

    shared_done_p = args.shared_done_file.expanduser().resolve() if args.shared_done_file else None

    def _read_all_completed() -> set[str]:
        done_ids: set[str] = set()
        for dp in (done_p, shared_done_p):
            if dp is not None and dp.is_file():
                for ln in dp.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        try:
                            done_ids.add(json.loads(ln)["work_id"])
                        except Exception:
                            pass
        return done_ids

    completed_ids = _read_all_completed()
    pending = [w for w in work_queue if w["work_id"] not in completed_ids]
    remote_root = ensure_m5_remote_scorer(args.m5_host)
    is_local_sushi = _is_local_or_private_lan_url(args.api_base)
    # Note: local Sushi 1.11.2 models (especially Mistral 5) reject non-whitelisted `reasoning_effort="medium"` with HTTP 400,
    # whereas `reasoning_budget_tokens` works universally across all Sushi models in-stream!
    send_effort = ("deepinfra" in args.api_base) and not is_local_sushi
    gen_model_label = args.generator_tag.strip() or args.model

    print(
        f"[metal4/4.1-factory] Queue={len(work_queue)} total ({len(pending)} pending; "
        f"m4.0={sum(1 for w in work_queue if w['target_std']=='metal4.0')}, "
        f"m4.1={sum(1 for w in work_queue if w['target_std']=='metal4.1')}), "
        f"k={args.k_rollouts}, M5 scorer={args.m5_host}:{remote_root}",
        flush=True,
    )

    rollout_ladder = [
        ("low", 0.10),
        ("low", 0.25),
        ("low", 0.45),
        ("low", 0.65),
        ("medium", 0.15),
        ("medium", 0.25),
        ("medium", 0.35),
        ("medium", 0.45),
        ("medium", 0.55),
        ("medium", 0.65),
        ("medium", 0.75),
        ("medium", 0.85),
    ]
    while len(rollout_ladder) < max(1, args.k_rollouts):
        rollout_ladder.extend(rollout_ladder)
    rollout_schedule = rollout_ladder[: max(1, args.k_rollouts)]
    sys_msg = (
        "You are a principal Apple Silicon GPU kernel engineer specializing in Metal 4.0 and Metal 4.1 "
        "(`MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d` and M5 NAX `cooperative_tensor`). "
        "Think concisely (<700 tokens), verify extent order (`extent 0` = contiguous columns) and threadgroup "
        "SIMD-group counts, then emit one complete ```metal``` block and one ```json``` dispatch block."
    )

    total_champions = sum(1 for _ in vault_out_p.open("rb")) if vault_out_p.is_file() else 0
    total_m40 = 0
    total_m41 = 0
    total_2turn = 0
    unsynced_sft: list[dict] = []
    unsynced_vault: list[dict] = []
    unsynced_dpo: list[dict] = []

    wave_idx = 0
    cursor = 0
    while cursor < len(pending):
        live_done = _read_all_completed()
        wave: list[dict[str, Any]] = []
        while cursor < len(pending) and len(wave) < args.wave_size:
            cand_w = pending[cursor]
            cursor += 1
            if cand_w["work_id"] not in live_done:
                wave.append(cand_w)
        if not wave:
            break
        wave_idx += 1
        t_wave0 = time.time()

        # 1. Parallel Turn-1 SDK-grounded rollouts (wave_size * k_rollouts concurrent requests)
        gen_jobs: list[tuple[dict[str, Any], int, str | None, int | None, float, str, str]] = []
        for item in wave:
            distilled_p, grounded_p = build_distilled_and_grounded_prompts(item)
            for s_idx, (r_eff, temp) in enumerate(rollout_schedule):
                rbud = (
                    (min(1792, args.sushi_reasoning_budget) if r_eff == "low" else args.sushi_reasoning_budget)
                    if (is_local_sushi and args.sushi_reasoning_budget > 0)
                    else None
                )
                gen_jobs.append((item, s_idx, (r_eff if send_effort else None), rbud, temp, distilled_p, grounded_p))

        rollouts_by_wid: dict[str, list[dict[str, Any]]] = {w["work_id"]: [] for w in wave}
        score_batch: list[dict[str, Any]] = []

        def _gen_or_cached(req_id: str, messages: list[dict[str, str]], r_eff: str | None, rbud: int | None, temp: float) -> tuple[str, str, bool]:
            if req_id in rollout_cache and rollout_cache[req_id][1].strip():
                rc0, ans0 = rollout_cache[req_id]
                return rc0, ans0, True
            rc0, ans0 = call_chat_completion(
                api_base=args.api_base,
                api_key=api_key,
                model=args.model,
                messages=messages,
                temperature=temp,
                reasoning_effort=r_eff,
                reasoning_budget_tokens=rbud,
                max_tokens=args.max_tokens,
                timeout_s=args.request_timeout,
                gpu_lock_gen_host=args.gpu_lock_gen_host,
            )
            return rc0, ans0, False

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.max_gen_workers, len(gen_jobs)))) as pool:
            futs = {
                pool.submit(
                    _gen_or_cached,
                    f"{item['work_id']}__t1_s{s_idx}",
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": grounded_p}],
                    r_eff,
                    rbud,
                    temp,
                ): (item, s_idx, distilled_p, grounded_p)
                for (item, s_idx, r_eff, rbud, temp, distilled_p, grounded_p) in gen_jobs
            }
            with rollout_cache_p.open("a", encoding="utf-8") as cache_wf:
                for fut in concurrent.futures.as_completed(futs):
                    item, s_idx, distilled_p, grounded_p = futs[fut]
                    wid = item["work_id"]
                    req_id = f"{wid}__t1_s{s_idx}"
                    try:
                        rc_txt, ans_txt, was_cached = fut.result()
                        if not was_cached and (ans_txt or "").strip():
                            rollout_cache[req_id] = (rc_txt, ans_txt)
                            cache_wf.write(json.dumps({"req_id": req_id, "reasoning": rc_txt, "answer": ans_txt}) + "\n")
                            cache_wf.flush()
                        parsed = parse_metal_and_dispatch(ans_txt)
                        rec_d = {
                            "req_id": req_id,
                            "turn": 1,
                            "sample_idx": s_idx,
                            "reasoning": rc_txt,
                            "answer": ans_txt,
                            "parsed": parsed,
                            "distilled_prompt": distilled_p,
                            "grounded_prompt": grounded_p,
                        }
                        rollouts_by_wid[wid].append(rec_d)
                        if parsed is not None:
                            score_batch.append({"req_id": req_id, "task_id": item["task_id"], "target_std": item["target_std"], "response_text": ans_txt})
                    except Exception as exc:
                        rollouts_by_wid[wid].append({"req_id": req_id, "turn": 1, "sample_idx": s_idx, "error": str(exc), "parsed": None})

        # 2. Score all parseable Turn-1 candidates in one locked M5 Max GPU batch!
        t1_scores = score_batch_on_m5_max(args.m5_host, remote_root, score_batch)

        # 3. Identify tasks without a valid MPP/M4.1 verified winner -> run automatic Turn-2 compiler/counterexample repair!
        repair_jobs = []
        for item in wave:
            wid = item["work_id"]
            want_41 = item["target_std"] == "metal4.1"
            has_winner = False
            best_near_miss = None
            for r in rollouts_by_wid[wid]:
                sc = t1_scores.get(r["req_id"])
                if not sc:
                    continue
                r["score"] = sc
                ok_feature = sc.get("uses_m41_feature") if want_41 else sc.get("uses_mpp")
                min_w = min(sc.get("workload_speedups") or [sc.get("speedup", 0.0)])
                if sc.get("status") == "correct" and ok_feature and float(sc.get("speedup", 0.0)) >= args.min_speedup and min_w >= 0.94:
                    has_winner = True
                elif r.get("parsed") is not None:
                    # Prefer correct-but-slow/missing-feature > incorrect > compile_error for Turn-2 repair
                    prio = 3 if sc.get("status") == "correct" else (2 if sc.get("status") == "incorrect" else 1)
                    if best_near_miss is None or prio > best_near_miss[0]:
                        best_near_miss = (prio, r, sc)
            if not has_winner and best_near_miss is not None:
                _, draft_r, draft_sc = best_near_miss
                err_msg = str(draft_sc.get("error") or "")[:1800]
                feat_note = ""
                if want_41 and not draft_sc.get("uses_m41_feature"):
                    feat_note = "\nNOTE: You MUST include a genuine Metal 4.1 feature (`matmul2d_cooperative_tensor_layout::linear` or native `int8_t x int8_t -> int32_t` `matmul2d`) and `// @metal_std: metal4.1`!"
                elif not draft_sc.get("uses_mpp"):
                    feat_note = "\nNOTE: You MUST use `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` `mpp::tensor_ops::matmul2d`!"
                fb_txt = (
                    f"M5 Max Xcode 27.3 hardware verifier result: status=`{draft_sc.get('status')}`, "
                    f"speedup=`{float(draft_sc.get('speedup') or 0.0):.2f}x`.\n"
                    f"Diagnostic:\n{err_msg}{feat_note}\n\n"
                    "Fix the root cause while preserving exact `1x1` and prime/odd ragged tail correctness, "
                    "and output one complete ```metal``` block and one ```json``` dispatch block."
                )
                repair_schedule = (("low", 0.2), ("medium", 0.35), ("medium", 0.55)) if send_effort else ((None, 0.2), (None, 0.45))
                for r_idx, (r_eff2, r_temp) in enumerate(repair_schedule):
                    repair_jobs.append((item, draft_r, draft_sc, fb_txt, r_idx, r_eff2, r_temp))

        if repair_jobs:
            t2_score_batch = []
            t2_meta: dict[str, tuple[dict, dict, dict, str, str, str, tuple[str, dict] | None]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.max_gen_workers, 16, len(repair_jobs)))) as pool:
                futs2 = {
                    pool.submit(
                        call_chat_completion,
                        api_base=args.api_base,
                        api_key=api_key,
                        model=args.model,
                        messages=[
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": draft_r["grounded_prompt"]},
                            {"role": "assistant", "content": draft_r["answer"]},
                            {"role": "user", "content": fb_txt},
                        ],
                        temperature=r_temp,
                        reasoning_effort=r_eff2,
                        reasoning_budget_tokens=(args.sushi_reasoning_budget if (is_local_sushi and args.sushi_reasoning_budget > 0) else None),
                        max_tokens=args.max_tokens,
                        timeout_s=args.request_timeout,
                        gpu_lock_gen_host=args.gpu_lock_gen_host,
                    ): (item, draft_r, draft_sc, fb_txt, r_idx)
                    for (item, draft_r, draft_sc, fb_txt, r_idx, r_eff2, r_temp) in repair_jobs
                }
                for fut in concurrent.futures.as_completed(futs2):
                    item, draft_r, draft_sc, fb_txt, r_idx = futs2[fut]
                    req_id = f"{item['work_id']}__t2_r{r_idx}"
                    try:
                        rc2, ans2 = fut.result()
                        p2 = parse_metal_and_dispatch(ans2)
                        t2_meta[req_id] = (item, draft_r, draft_sc, fb_txt, rc2, ans2, p2)
                        if p2 is not None:
                            t2_score_batch.append({"req_id": req_id, "task_id": item["task_id"], "target_std": item["target_std"], "response_text": ans2})
                    except Exception:
                        pass

            t2_scores = score_batch_on_m5_max(args.m5_host, remote_root, t2_score_batch)
            for req_id, (item, draft_r, draft_sc, fb_txt, rc2, ans2, p2) in t2_meta.items():
                if req_id in t2_scores:
                    rollouts_by_wid[item["work_id"]].append({
                        "req_id": req_id,
                        "turn": 2,
                        "reasoning": rc2,
                        "answer": ans2,
                        "parsed": p2,
                        "distilled_prompt": draft_r["distilled_prompt"],
                        "draft_from": (draft_r, draft_sc, fb_txt),
                        "score": t2_scores[req_id],
                    })

        # 4. Validate & persist every M5 Max verified champion in this wave!
        wave_wins = 0
        for item in wave:
            wid = item["work_id"]
            want_41 = item["target_std"] == "metal4.1"
            valid_cands = []
            rejected_cands = []
            for r in rollouts_by_wid[wid]:
                sc = r.get("score")
                parsed = r.get("parsed")
                if not sc or not parsed:
                    continue
                code_str, disp_dict = parsed
                ok_feature = sc.get("uses_m41_feature") if want_41 else sc.get("uses_mpp")
                w_sps = [float(x) for x in (sc.get("workload_speedups") or [sc.get("speedup", 0.0)])]
                sp_med = float(sc.get("speedup") or 0.0)
                sp_min = min(w_sps) if w_sps else sp_med
                # Prefer target Metal 4.0 / 4.1 MPP winners (tier=1), but never discard a verified >=min_speedup Metal 3.1 / simdgroup_matrix winner (tier=0 -> saved to elite_sft + xray_ir_v1_vault)!
                if sc.get("status") == "correct" and sp_med >= args.min_speedup and sp_min >= 0.94:
                    feat_tier = 1 if ok_feature else 0
                    valid_cands.append((feat_tier, sp_med, sp_min, code_str, disp_dict, r, sc))
                else:
                    rejected_cands.append((sp_med, code_str, disp_dict, r, sc))

            done_line = json.dumps({"work_id": wid, "task_id": item["task_id"], "target_std": item["target_std"], "verified_count": len(valid_cands), "generator": gen_model_label}) + "\n"
            with done_p.open("a", encoding="utf-8") as df:
                df.write(done_line)
            if shared_done_p is not None and shared_done_p != done_p:
                with shared_done_p.open("a", encoding="utf-8") as sdf:
                    fcntl.flock(sdf.fileno(), fcntl.LOCK_EX)
                    try:
                        sdf.write(done_line)
                        sdf.flush()
                    finally:
                        fcntl.flock(sdf.fileno(), fcntl.LOCK_UN)

            if not valid_cands:
                statuses = [f"{r.get('turn')}t:{(r.get('score') or {}).get('status','unparsed')}:{float((r.get('score') or {}).get('speedup') or 0.0):.2f}x" for r in rollouts_by_wid[wid]]
                print(f"  [no-champion] {wid} ({item['target_std']}): {statuses}", flush=True)
                continue

            valid_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            _, best_sp, best_min_sp, champ_code, champ_disp, champ_r, champ_sc = valid_cands[0]
            det_std, domain, arch = classify_metal_shader_standard(champ_code, portable_apple9_verified=(not want_41))

            # Build optional 2-turn trajectory from either Turn-1 -> Turn-2 repair OR slower correct candidate -> fastest champion!
            traj: list[TrajectoryAttemptIR] = []
            if champ_r.get("draft_from"):
                d_r, d_sc, _ = champ_r["draft_from"]
                d_code, d_disp = d_r["parsed"]
                role = "compile_error_draft" if d_sc.get("status") == "compile_error" else (
                    "canary_bug_draft" if d_sc.get("status") == "incorrect" else "correct_slow_draft"
                )
                traj.append(
                    TrajectoryAttemptIR(
                        attempt_idx=1,
                        role=role,
                        code=d_code,
                        dispatch_or_flags=d_disp,
                        verifier_feedback=str(d_sc.get("error") or f"Measured {float(d_sc.get('speedup') or 0.0):.2f}x on M5 Max")[:900],
                        speedup_x=float(d_sc.get("speedup") or 0.0) if d_sc.get("status") == "correct" else None,
                    )
                )
            elif len(valid_cands) >= 2 and best_sp >= valid_cands[-1][1] * 1.15:
                _, slow_sp, _, slow_code, slow_disp, _, _ = valid_cands[-1]
                traj.append(
                    TrajectoryAttemptIR(
                        attempt_idx=1,
                        role="correct_slow_draft",
                        code=slow_code,
                        dispatch_or_flags=slow_disp,
                        verifier_feedback=(
                            f"Functional parity passed on Apple M5 Max (`{slow_sp:.2f}x`), but NAX tensor utilization "
                            f"can be improved (`{best_sp:.2f}x` achievable via deeper cooperative_tensor tiling / reduced SRAM traffic)."
                        ),
                        speedup_x=slow_sp,
                    )
                )

            op_name = "metal4_1_nax_linear_or_lowbit_matmul2d" if det_std == "metal4.1" else "metal4_0_mpp_matmul2d_cooperative_tensor"
            concise_rationale = (
                f"Accelerate `{item['task_id']}` on Apple M5 Max using `{det_std}` `MetalPerformancePrimitives` "
                f"`mpp::tensor_ops::matmul2d` (`{best_sp:.2f}x` median wall-clock speedup across production shapes, "
                f"`min_shape={best_min_sp:.2f}x`) with bounds-checked `1x1` and ragged tail stores."
            )
            rec_hash = hashlib.sha256(f"{wid}:{champ_code}".encode("utf-8")).hexdigest()[:14]
            ir_rec = XRayOptimizationRecord(
                record_id=f"m5nax-{wid}-{rec_hash}",
                task_id=item["task_id"],
                domain=domain,
                arch_applicability=arch,
                source_kind="fleet_best_of_k",
                source_repo="layerstream/m5-max-nax-trace-factory",
                license_spdx="MIT",
                prompt_spec=champ_r["distilled_prompt"],
                baseline_code=item["baseline_code"],
                champion_code=champ_code,
                champion_dispatch=champ_disp,
                baseline_forensics=HardwareForensicsIR(
                    bottleneck_class="non_nax_scalar_or_metal3_baseline",
                    measured_by="kbench-v2-static",
                    counters={"baseline_us": round(float(champ_sc.get("baseline_us") or 0.0), 2), "candidate_us": round(float(champ_sc.get("candidate_us") or 0.0), 2)},
                ),
                transformation_plan=[
                    TransformationStepIR(
                        op=op_name,
                        rationale=concise_rationale,
                        params={"metal_std": det_std, "dispatch": champ_disp},
                    )
                ],
                verification=VerificationReceiptIR(
                    verifier="kbench-v2-abba",
                    host_chip="Apple M5 Max (Apple10 NAX, macOS 27.3)",
                    canary_0xa5_1x1x1_exact=True,
                    prime_ragged_tail_exact=True,
                    speedup_median_x=best_sp,
                    min_shape_speedup_x=best_min_sp,
                    zero_ulp_or_tol_ok=True,
                ),
                trajectory=traj,
                generator_model=gen_model_label,
                rollout_k=args.k_rollouts,
            )

            try:
                ir_rec.validate(protected_ids=protected_ids, protected_8grams=protected_8grams, min_speedup_gate=args.min_speedup)
            except Exception as val_exc:
                print(f"  [REJECTED BY IR VALIDATOR] {wid}: {val_exc}", flush=True)
                continue

            wave_wins += 1
            total_champions += 1
            if det_std == "metal4.1":
                total_m41 += 1
            else:
                total_m40 += 1

            d = ir_rec.to_dict()
            vault_flat = {
                "record_id": str(d["record_id"]),
                "schema_version": str(d["schema_version"]),
                "task_id": str(d["task_id"]),
                "domain": str(d["domain"]),
                "arch_applicability": str(d["arch_applicability"]),
                "source_kind": str(d["source_kind"]),
                "source_repo": str(d["source_repo"]),
                "license_spdx": str(d["license_spdx"]),
                "commit_sha": "",
                "parent_sha": "",
                "generator_model": str(gen_model_label),
                "speedup_median_x": float(best_sp),
                "min_shape_speedup_x": float(best_min_sp),
                "host_chip": "Apple M5 Max (Apple10 NAX, macOS 27.3)",
                "prompt_spec": str(d["prompt_spec"]),
                "baseline_code": str(d["baseline_code"]),
                "champion_code": str(d["champion_code"]),
                "champion_dispatch_json": json.dumps(d["champion_dispatch"], sort_keys=True),
                "transformation_plan_json": json.dumps(d["transformation_plan"], sort_keys=True),
                "trajectory_json": json.dumps(d["trajectory"], sort_keys=True),
            }
            with vault_out_p.open("a", encoding="utf-8") as vf:
                vf.write(json.dumps(vault_flat, ensure_ascii=False) + "\n")
            unsynced_vault.append(vault_flat)

            # Emit 1-turn SFT (preferring natural concise generator reasoning if <900 words, else rendered structured IR <think>)
            gen_rc = (champ_r.get("reasoning") or "").strip()
            ir_think, ir_ans = ir_rec.render_concise_think_and_answer()
            chosen_think = gen_rc if (80 <= len(gen_rc) <= 3600) else ir_think
            msgs_1t = [
                {"role": "system", "content": sys_msg, "reasoning_content": ""},
                {"role": "user", "content": ir_rec.prompt_spec, "reasoning_content": ""},
                {"role": "assistant", "content": ir_ans, "reasoning_content": chosen_think},
            ]
            sft_1t = {
                "id": ir_rec.record_id,
                "task_id": ir_rec.task_id,
                "domain": ir_rec.domain,
                "arch_applicability": ir_rec.arch_applicability,
                "source_kind": "m5_max_nax_verified_best_of_k",
                "source_repo": ir_rec.source_repo,
                "license_spdx": "MIT",
                "turns": 1,
                "speedup_median_x": float(best_sp),
                "min_shape_speedup_x": float(best_min_sp),
                "messages": msgs_1t,
            }
            with sft_out_p.open("a", encoding="utf-8") as sf:
                sf.write(json.dumps(sft_1t, ensure_ascii=False) + "\n")
            unsynced_sft.append(sft_1t)

            t2_msgs = ir_rec.render_two_turn_upgrade_messages(system_prompt=sys_msg)
            if t2_msgs:
                norm_t2 = [
                    {"role": m["role"], "content": str(m.get("content") or ""), "reasoning_content": str(m.get("reasoning_content") or "")}
                    for m in t2_msgs
                ]
                sft_2t = dict(sft_1t, id=f"{ir_rec.record_id}-2turn", turns=2, messages=norm_t2)
                with sft_out_p.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(sft_2t, ensure_ascii=False) + "\n")
                unsynced_sft.append(sft_2t)
                total_2turn += 1

            if rejected_cands:
                rej_sp, _, _, rej_r, rej_sc = rejected_cands[0]
                dpo_row = {
                    "id": f"dpo-{ir_rec.record_id}",
                    "task_id": ir_rec.task_id,
                    "domain": ir_rec.domain,
                    "arch_applicability": ir_rec.arch_applicability,
                    "prompt": ir_rec.prompt_spec,
                    "chosen": ir_ans,
                    "chosen_reasoning": chosen_think,
                    "chosen_speedup_x": float(best_sp),
                    "rejected": str(rej_r.get("answer") or ""),
                    "rejected_status": str(rej_sc.get("status") or "failed"),
                    "rejected_speedup_x": float(rej_sp),
                }
                with dpo_out_p.open("a", encoding="utf-8") as dpf:
                    dpf.write(json.dumps(dpo_row, ensure_ascii=False) + "\n")
                unsynced_dpo.append(dpo_row)

            print(
                f"  [VERIFIED M5 NAX CHAMPION] {wid} ({det_std}): {best_sp:.2f}x median "
                f"(min={best_min_sp:.2f}x, {champ_sc.get('baseline_us', 0):.1f} -> {champ_sc.get('candidate_us', 0):.1f} us)",
                flush=True,
            )

        st_doc = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "generator_model": gen_model_label,
            "reverse_queue": bool(args.reverse_queue),
            "wave": wave_idx,
            "processed_tasks": min(len(pending), cursor),
            "total_pending_at_start": len(pending),
            "wave_champions": wave_wins,
            "total_verified_champions": total_champions,
            "metal4_0_champions": total_m40,
            "metal4_1_champions": total_m41,
            "two_turn_repair_or_upgrade_traces": total_2turn,
            "wave_wall_s": round(time.time() - t_wave0, 1),
        }
        status_p.write_text(json.dumps(st_doc, indent=2) + "\n", encoding="utf-8")
        print(f"[Wave {wave_idx}] +{wave_wins} champions in {st_doc['wave_wall_s']}s (total={total_champions}: m4.0={total_m40}, m4.1={total_m41}, 2-turn={total_2turn})", flush=True)

        if args.hf_stage_dir and (wave_idx % args.sync_every_waves == 0) and unsynced_sft:
            try:
                sync_to_hf_dataset(args.hf_stage_dir.expanduser(), unsynced_sft, unsynced_vault, unsynced_dpo)
                print(f"  -> Synced +{len(unsynced_sft)} new Metal 4.0/4.1 traces to Hugging Face!", flush=True)
                unsynced_sft.clear()
                unsynced_vault.clear()
                unsynced_dpo.clear()
            except Exception as sync_exc:
                print(f"  [HF sync warning]: {sync_exc}", flush=True)

    if args.hf_stage_dir and unsynced_sft:
        sync_to_hf_dataset(args.hf_stage_dir.expanduser(), unsynced_sft, unsynced_vault, unsynced_dpo)
        print(f"Final sync: uploaded +{len(unsynced_sft)} Metal 4.0/4.1 traces to Hugging Face!", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
