#!/usr/bin/env python3
"""Run unmodified public `Stock 1214 T=1` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on DeepInfra across the @0xmagnus 4-suite battery (`GPQA 198`, `LCB53 @ 64K`, `Olympiad63`, `Agentic19`) for pennies ($0 RunPod GPU waste)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import run_runpod_looped_eval_1214 as R  # type: ignore


def load_deepinfra_key() -> str:
    if os.environ.get("DEEPINFRA_API_KEY", "").strip():
        return os.environ["DEEPINFRA_API_KEY"].strip()
    for env_p in (
        Path(".env"),
        Path.home() / ".env",
    ):
        if not env_p.is_file():
            continue
        for raw in env_p.read_text(encoding="utf-8").splitlines():
            ln = raw.strip()
            if ln.startswith("export "):
                ln = ln[len("export ") :].strip()
            if ln.startswith("DEEPINFRA_API_KEY="):
                val = ln.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("DEEPINFRA_API_KEY not found in environment or .env")


def main() -> int:
    key = load_deepinfra_key()
    os.environ["DEEPINFRA_API_KEY"] = key
    api_base = "https://api.deepinfra.com/v1/openai"
    model = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    out_root = Path(
        os.environ.get(
            "LAYERSTREAM_EVAL_OUT",
            str(SCRIPT_DIR.parent / "runs/runpod_eval_1214/public_4suite"),
        )
    )
    out_root.mkdir(parents=True, exist_ok=True)

    # Monkey-patch R.vllm_chat to inject Authorization header for DeepInfra (never logging key)
    import time
    import urllib.error
    import urllib.request

    def deepinfra_chat(api_base_url: str, payload: dict, *, vllm_xargs: dict | None = None, timeout_s: float = 1800.0):
        body = dict(payload)
        if body.get("reasoning_effort") == "medium":
            body["reasoning_effort"] = "high"
        url = f"{api_base_url.rstrip('/')}/chat/completions"
        data = json.dumps(body).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(5):
            t0 = time.monotonic()
            req = urllib.request.Request(
                url,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                    "User-Agent": "layerstream-deepinfra-stock/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8")), time.monotonic() - t0
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"DeepInfra HTTP {exc.code}: {err_txt[:400]}")
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise last_err from exc
                time.sleep(min(20.0, 2.0 * (attempt + 1)))
            except Exception as exc:
                last_err = exc
                time.sleep(min(20.0, 2.0 * (attempt + 1)))
        assert last_err is not None
        raise last_err

    R.vllm_chat = deepinfra_chat  # type: ignore

    report = {}
    print("[DeepInfra Stock T=1] Starting GPQA Diamond (198)...", flush=True)
    report["gpqa_diamond_198"] = R.eval_gpqa_diamond_runpod(
        api_base=api_base, model_name=model, arm_name="stock_t1_deepinfra",
        out_dir=out_root / "gpqa_stock_t1", vllm_xargs=None, workers=24,
    )
    print("[DeepInfra Stock T=1] Starting Olympiad Math (63)...", flush=True)
    report["olympiad_math_63"] = R.eval_olympiad_math63_runpod(
        api_base=api_base, model_name=model, arm_name="stock_t1_deepinfra",
        out_dir=out_root / "olympiad63_stock_t1", vllm_xargs=None, workers=24,
    )
    print("[DeepInfra Stock T=1] Starting LiveCodeBench 53 @ 64K...", flush=True)
    report["lcb53_64k"] = R.eval_lcb53_64k_runpod(
        api_base=api_base, model_name=model, arm_name="stock_t1_deepinfra",
        out_dir=out_root / "lcb53_stock_t1", vllm_xargs=None, workers=18,
    )
    print("[DeepInfra Stock T=1] Starting Agentic19...", flush=True)
    import subprocess
    ag_dir = out_root / "agentic19_stock_t1"
    ag_dir.mkdir(parents=True, exist_ok=True)
    if not (ag_dir / "summary.json").is_file():
        subprocess.run(
            [
                sys.executable,
                str(R.BENCH_MANIFESTS / "agentic_tool_eval.py"),
                "--server", api_base,
                "--model", model,
                "--arm", "stock_t1_deepinfra",
                "--max-turns", "8",
                "--max-tokens", "16384",
                "--concurrency", "12",
                "--api-key-env", "DEEPINFRA_API_KEY",
                "--out", str(ag_dir),
            ],
            check=True,
            timeout=2400.0,
        )
    report["agentic19"] = json.loads((ag_dir / "summary.json").read_text(encoding="utf-8"))
    (out_root / "deepinfra_stock_t1_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[DeepInfra Stock T=1] ALL 4 SUITES DONE:", json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
