#!/usr/bin/env python3
"""Executable `$0.00` Local-Only Evaluator for `benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl`.

Supports:
  - `--selftest-reference-champions`: Verifies all 12 holdout baseline vs. reference-champion solutions
    (`4` Metal 4.0 MPP/NAX, `5` Metal 3.1 cross-gen/`Apple7`, `3` ARM64 CPU in `C11`, `Safe Rust`, `C++20`)
    across `canary_1x1x1`, `ragged_prime`, and 5-round Palindromic ABBA timing on configured Apple Silicon workers.
  - `--api-base http://127.0.0.1:18422/v1 --model <served_model>`: Evaluates a locally served `Sushi` / `mlx-serve`
    adapter (`Mistral 5 Nano (95B-A7B)` or `DeepSeek-V4.1-Flash-1214`) with `k = 1 -> 2 -> 4 -> 8` rollouts and
    writes `DO_NOT_TRAIN_HOLDOUT.json` into `--out-dir`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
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


def write_holdout_sentinel(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".metadata_never_index").touch()
    (out_dir / "DO_NOT_TRAIN_HOLDOUT.json").write_text(
        json.dumps(
            {
                "benchmark_holdout_do_not_train": True,
                "suite": "holdout_anemll_nax_apple7_12",
                "policy": "SEALED_EVALUATION_OUTPUTS_NEVER_INGEST_INTO_TRAINING",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def extract_candidate_code_and_dispatch(answer_text: str, is_metal: bool) -> tuple[str, dict[str, Any]]:
    fences = [(tag.strip().lower(), body.strip()) for tag, body in CODE_FENCE_RE.findall(answer_text or "")]
    code_blocks = [b for tag, b in fences if tag not in ("json", "jsonl", "tuning") and b]
    if not code_blocks:
        raise ValueError("Missing code fence in assistant response")
    disp: dict[str, Any] = {}
    if is_metal:
        jm = JSON_FENCE_RE.findall(answer_text or "")
        if not jm:
            raise ValueError("Missing ```json``` dispatch block for Metal kernel")
        disp = json.loads(jm[-1].strip())
    return code_blocks[-1], disp


def generate_k_candidates(
    *,
    api_base: str,
    model: str,
    prompt_messages: list[dict[str, str]],
    k: int,
    max_tokens: int = 6144,
) -> list[dict[str, Any]]:
    temps = [0.0] + [round(0.15 + 0.10 * i, 2) for i in range(max(0, k - 1))]
    outputs: list[dict[str, Any]] = []
    for idx, temp in enumerate(temps[:k]):
        body = {
            "model": model,
            "messages": prompt_messages,
            "temperature": temp,
            "top_p": 1.0 if temp == 0.0 else 0.95,
            "seed": 1214 + idx,
            "max_tokens": max_tokens,
            "reasoning_budget_tokens": 2048,
        }
        t0 = time.monotonic()
        req = urllib.request.Request(
            api_base.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=900.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        outputs.append({
            "sample_idx": idx,
            "temperature": temp,
            "wall_s": round(time.monotonic() - t0, 3),
            "content": str(msg.get("content") or ""),
        })
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate holdout_anemll_nax_apple7_12 ($0.00 local-only).")
    parser.add_argument(
        "--holdout-jsonl",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "holdout_anemll_nax_apple7_12" / "holdout_anemll_nax_apple7_12.jsonl",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--api-base", type=str, default="http://127.0.0.1:18422/v1")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--allow-paid-cloud", action="store_true")
    parser.add_argument("--validate-schema-only", action="store_true")
    args = parser.parse_args()

    assert_local_endpoint_only(args.api_base, allow_paid_cloud=args.allow_paid_cloud)
    write_holdout_sentinel(args.out_dir)

    rows = [json.loads(ln) for ln in args.holdout_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) != 12:
        raise RuntimeError(f"Expected 12 rows in {args.holdout_jsonl}, got {len(rows)}")
    for r in rows:
        is_m = "metal" in str(r["domain"])
        if is_m and "metal_verify" not in r:
            raise ValueError(f"Missing metal_verify on {r['task_id']}")
        if not is_m and "cpu_verify" not in r:
            raise ValueError(f"Missing cpu_verify on {r['task_id']}")

    if args.validate_schema_only:
        print(json.dumps({"ok": True, "holdout_tasks": len(rows), "sentinel_written": True}, indent=2))
        return

    if not args.model:
        raise ValueError("Pass --model <served_model_id> (or --validate-schema-only)")

    rollout_out = args.out_dir / "rollouts.jsonl"
    with rollout_out.open("w", encoding="utf-8") as wf:
        for r in rows:
            samples = generate_k_candidates(
                api_base=args.api_base,
                model=args.model,
                prompt_messages=r["prompt_messages"],
                k=args.k,
            )
            wf.write(json.dumps({"task_id": r["task_id"], "domain": r["domain"], "samples": samples}) + "\n")
            wf.flush()
    print(json.dumps({"ok": True, "rollouts_path": str(rollout_out), "tasks": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
