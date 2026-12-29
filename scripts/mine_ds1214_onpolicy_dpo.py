#!/usr/bin/env python3
"""On-Policy Failure Miner for DeepSeek-V4.1-Flash-1214 against warm M5 Max Sushi.

Connects directly to the already-loaded Sushi server on 192.168.71.52:50549/v1
(does NOT restart or stop PID 63740), mines failures across the 48 train + 12 canary
prompts using the 4-pillar hardware verifiers from run_mistral5_onpolicy_dpo.py,
and writes DPO pairs (`onpolicy_dpo_train.jsonl`, `onpolicy_dpo_val.jsonl`,
`dpo_mining_report.json`) with immediate per-prompt rollout caching.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path(
    "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"
)
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    ABL_DIR,
    CANARY_12,
    COMBINED_48,
)
from run_mistral5_onpolicy_dpo import (  # noqa: E402
    _classify_pillar,
    _read_jsonl,
    _trim_reasoning,
    _verify_rollout,
)


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [ds1214-mine] {msg}", flush=True)


def _ds1214_chat_completion(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 8192,
    reasoning_effort: str = "medium",
    temperature: float = 0.0,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    ch = (raw.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return {
        "content": str(msg.get("content") or ""),
        "reasoning_content": str(msg.get("reasoning_content") or ""),
        "finish_reason": str(ch.get("finish_reason") or ""),
        "completion_tokens": int((raw.get("usage") or {}).get("completion_tokens") or 0),
        "wall_s": round(dt, 2),
    }


def _resolve_model_id(api_base: str) -> str:
    req = urllib.request.Request(f"{api_base.rstrip('/')}/models", method="GET")
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    data = raw.get("data") or []
    if not data:
        raise RuntimeError(f"No models returned by {api_base}/models: {raw}")
    return str(data[0]["id"])


def _mine_split(
    api_base: str,
    model_id: str,
    rows: list[dict[str, Any]],
    split: str,
    cache_dir: Path,
    rollout_sig: str,
    *,
    max_tokens: int,
    reasoning_effort: str,
    temperature: float,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    per_pillar_counts: dict[str, dict[str, int]] = {}
    err_counter: dict[str, Counter[str]] = {}

    for idx, row in enumerate(rows):
        pillar = _classify_pillar(row, idx, split)
        tid = str(row.get("task_id") or row.get("id") or f"{split}_{idx}")
        msgs = row["messages"]
        prompt_msgs = [{"role": m["role"], "content": m["content"]} for m in msgs[:-1]]
        chosen_asst = dict(msgs[-1])
        sig = hashlib.sha256(
            json.dumps(
                {
                    "adapter_sig": rollout_sig,
                    "split": split,
                    "idx": idx,
                    "tid": tid,
                    "msgs": prompt_msgs,
                    "reasoning_effort": reasoning_effort,
                    "max_tokens": max_tokens,
                    "v": "ds1214_mine_v1",
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:12]
        cache_p = cache_dir / f"{split}_{idx:02d}_{sig}.json"

        rec: dict[str, Any] | None = None
        if cache_p.is_file():
            try:
                loaded = json.loads(cache_p.read_text(encoding="utf-8"))
                if not loaded.get("infra_error"):
                    rec = loaded
            except Exception:
                rec = None

        if rec is None:
            _log(
                f"Mining {split}[{idx:02d}/{len(rows)}] {pillar}/{tid} "
                f"(effort={reasoning_effort}, max_tokens={max_tokens})..."
            )
            try:
                gen = _ds1214_chat_completion(
                    api_base,
                    model_id,
                    prompt_msgs,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    timeout_s=timeout_s,
                )
                ans = gen["content"]
                rsn = gen["reasoning_content"]
                ok, infra_error, missing_fence, detail = _verify_rollout(pillar, tid, ans)
                if not ans.strip() and not infra_error and gen["finish_reason"] == "length":
                    detail = "length_cap_empty"
                rec = {
                    "split": split,
                    "idx": idx,
                    "task_id": tid,
                    "group_id": str(row.get("group_id") or tid),
                    "pillar": pillar,
                    "ok": ok,
                    "infra_error": infra_error,
                    "missing_fence": missing_fence,
                    "finish_reason": gen["finish_reason"],
                    "completion_tokens": gen["completion_tokens"],
                    "wall_s": gen["wall_s"],
                    "detail": detail,
                    "reasoning_content": rsn,
                    "content": ans,
                }
            except Exception as exc:
                rec = {
                    "split": split,
                    "idx": idx,
                    "task_id": tid,
                    "group_id": str(row.get("group_id") or tid),
                    "pillar": pillar,
                    "ok": False,
                    "infra_error": True,
                    "missing_fence": True,
                    "finish_reason": "error",
                    "completion_tokens": 0,
                    "wall_s": 0.0,
                    "detail": f"http:{exc}"[:200],
                    "reasoning_content": "",
                    "content": "",
                }
            if not rec["infra_error"]:
                cache_p.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        st = per_pillar_counts.setdefault(pillar, {"total": 0, "passed": 0, "failed_mined": 0, "infra_error": 0})
        st["total"] += 1
        if rec.get("infra_error"):
            st["infra_error"] += 1
        elif rec.get("ok"):
            st["passed"] += 1
        else:
            st["failed_mined"] += 1
            err_counter.setdefault(pillar, Counter())[str(rec.get("detail") or "")[:100]] += 1
            rej_asst = {
                "role": "assistant",
                "reasoning_content": _trim_reasoning(str(rec.get("reasoning_content") or "")),
                "content": str(rec.get("content") or ""),
            }
            pairs.append({
                "group_id": str(row.get("group_id") or tid),
                "pillar": pillar,
                "rejected_error": str(rec.get("detail") or "")[:200],
                "chosen": [*prompt_msgs, chosen_asst],
                "rejected": [*prompt_msgs, rej_asst],
            })
        _log(
            f"  {split}[{idx:02d}] {pillar}/{tid}: ok={rec['ok']} infra={rec['infra_error']} "
            f"tok={rec['completion_tokens']} wall={rec['wall_s']}s detail={str(rec['detail'])[:90]}"
        )

    summary = {
        "split": split,
        "total_prompts": len(rows),
        "mined_failure_pairs": len(pairs),
        "per_pillar": per_pillar_counts,
        "top_errors": {p: c.most_common(5) for p, c in err_counter.items()},
    }
    return pairs, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default="http://192.168.71.52:50549/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--work-dir", default=str(ABL_DIR / "ds1214_onpolicy_rpo_v1"))
    ap.add_argument("--rollout-sig", default="ds1214_purified48_v2_wiseft_045")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    args = ap.parse_args()

    work = Path(args.work_dir)
    mine_dir = work / "mined_rollouts"
    work.mkdir(parents=True, exist_ok=True)

    model_id = args.model or _resolve_model_id(args.api_base)
    _log(
        f"Connected to warm M5 Max Sushi at {args.api_base} model={model_id} "
        f"rollout_sig={args.rollout_sig} out={work}"
    )

    train_rows = _read_jsonl(COMBINED_48)
    val_rows = _read_jsonl(CANARY_12)
    train_pairs, train_sum = _mine_split(
        args.api_base,
        model_id,
        train_rows,
        "train",
        mine_dir,
        args.rollout_sig,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        timeout_s=args.timeout_s,
    )
    val_pairs, val_sum = _mine_split(
        args.api_base,
        model_id,
        val_rows,
        "val",
        mine_dir,
        args.rollout_sig,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        timeout_s=args.timeout_s,
    )

    dpo_train_p = work / "onpolicy_dpo_train.jsonl"
    dpo_val_p = work / "onpolicy_dpo_val.jsonl"
    dpo_train_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_pairs), encoding="utf-8")
    dpo_val_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_pairs), encoding="utf-8")
    report = {
        "api_base": args.api_base,
        "model_id": model_id,
        "rollout_sig": args.rollout_sig,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "train": train_sum,
        "val": val_sum,
    }
    (work / "dpo_mining_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Mining COMPLETE: train_pairs={len(train_pairs)}, val_pairs={len(val_pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
