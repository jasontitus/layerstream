#!/usr/bin/env python3
"""Mine Stock Mistral 5 Nano (95B-A7B) greedy on-policy rollouts on the 22 non-ANE gold36 prompts.

Runs 100% locally ($0.00) on the 64 GB Apple M2 Max while M5 Max & Mac Studio are busy.
Produces `surgical_ws/data/onpolicy_gold22_non_ane_dpo.jsonl` in the exact schema of
`onpolicy_ane14_dpo_r2.jsonl` so the two can be concatenated into a 34-pair 4-pillar
Clean-Stock on-policy DPO dataset immediately after `task-22290` completes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path("/Users/jasontitus/experiments/layerstream")
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    _boot_local_mistral5,
    _chat_completion,
    _wait_port_down,
)
from run_mistral5_onpolicy_dpo import _read_jsonl  # noqa: E402
from run_mistral5_surgical_layerstream import ABL_DIR, _log  # noqa: E402

LOC_DATA = ABL_DIR / "surgical_ws" / "data"
GOLD36_PATH = LOC_DATA / "cleanstock_gold36_sft.jsonl"
OUT_PATH = LOC_DATA / "onpolicy_gold22_non_ane_dpo.jsonl"
ANE_PILLARS = {"ds6_ane_gold", "ane_mil_l2c", "ane_mil_orth"}
PORT = 18427


def _stop_local_mistral5(port: int = PORT) -> None:
    pid_p = Path(f"/tmp/sushi_local_m5_{port}.pid")
    if pid_p.is_file():
        try:
            old_pid = int(pid_p.read_text(encoding="utf-8").strip())
            os.kill(old_pid, signal.SIGTERM)
        except Exception:
            pass
    subprocess.run(["pkill", "-f", f"sushi --serve.*--port {port}"], check=False)
    _wait_port_down("127.0.0.1", port, pid_path=pid_p, timeout_s=15.0)
    try:
        pid_p.unlink(missing_ok=True)
    except Exception:
        pass


def _detect_tags(pillar: str, chosen: str, rejected: str, finish_reason: str) -> list[str]:
    tags: list[str] = []
    if finish_reason == "length":
        tags.append("length_cap")
    rej_fences = re.findall(r"```([a-zA-Z0-9_+-]*)", rejected)
    ch_fences = re.findall(r"```([a-zA-Z0-9_+-]*)", chosen)
    if ch_fences and not rej_fences:
        tags.append("missing_fence")
    if pillar == "metal_nax" and "metal" not in rej_fences:
        tags.append("missing_metal_fence")
    if pillar == "univ_hybrid_objc":
        if "release]" in rejected:
            tags.append("release]")
        if "IOSurfaceRelease" in rejected:
            tags.append("IOSurfaceRelease")
        if "CoreVideo" not in rejected and "kCVPixelFormat" in rejected:
            tags.append("missing_CoreVideo")
        if not any(f in ("objc", "objective-c", "obj-c", "m", "c", "cpp") for f in rej_fences):
            tags.append("missing_objc_fence")
    if pillar in ("cpu_xray", "cpu_xray_embedded"):
        if not any(f in ("c", "cpp", "c++", "asm", "s") for f in rej_fences):
            tags.append("missing_c_fence")
    if len(rej_fences) != len(ch_fences):
        tags.append(f"fence_count_{len(rej_fences)}vs{len(ch_fences)}")
    return tags


def main() -> int:
    if not GOLD36_PATH.is_file():
        raise FileNotFoundError(f"Missing {GOLD36_PATH}")

    non_ane_rows = [r for r in _read_jsonl(GOLD36_PATH) if r.get("pillar") not in ANE_PILLARS]
    assert len(non_ane_rows) == 22, f"Expected 22 non-ANE rows in {GOLD36_PATH}, got {len(non_ane_rows)}"

    # Sanity check final message role
    for r in non_ane_rows:
        msgs = r.get("messages") or []
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            raise RuntimeError(f"Invalid message structure in {r.get('group_id')}: roles={[m.get('role') for m in msgs]}")

    done_gids: set[str] = set()
    existing_pairs: list[dict[str, Any]] = []
    if OUT_PATH.is_file():
        existing_pairs = _read_jsonl(OUT_PATH)
        done_gids = {str(x.get("group_id")) for x in existing_pairs if x.get("group_id")}
        _log("mine_gold22", f"Resuming with {len(done_gids)} already-mined rows in {OUT_PATH.name}")

    pending = [r for r in non_ane_rows if str(r.get("group_id")) not in done_gids]
    if not pending:
        _log("mine_gold22", f"All 22 non-ANE rows already mined in {OUT_PATH}")
        return 0

    _log("mine_gold22", f"Booting local Stock Mistral 5 on M2 Max (port={PORT}) to mine {len(pending)}/{len(non_ane_rows)} prompts...")
    t_start = time.time()
    mined_new = 0
    skipped = 0
    api, mod = _boot_local_mistral5(None, port=PORT)
    try:
        with OUT_PATH.open("a", encoding="utf-8") as fout:
            for idx, row in enumerate(pending, 1):
                gid = str(row["group_id"])
                pillar = str(row["pillar"])
                chosen_msgs = row["messages"]
                prompt_msgs = [
                    {"role": m["role"], "content": m["content"]}
                    for m in chosen_msgs[:-1]
                ]
                chosen_asst = str(chosen_msgs[-1].get("content") or "")
                try:
                    resp = _chat_completion(
                        api,
                        mod,
                        prompt_msgs,
                        max_tokens=8192,
                        reasoning_budget_tokens=2048,
                        timeout_s=360.0,
                    )
                except Exception as exc:
                    _log("mine_gold22", f"  [{idx:2d}/{len(pending)}] {pillar}/{gid}: HTTP ERROR {exc}")
                    skipped += 1
                    continue

                rej_content = str(resp.get("content") or "").strip()
                rej_rc = str(resp.get("reasoning_content") or "")
                toks = int(resp.get("completion_tokens") or 0)
                fin = str(resp.get("finish_reason") or "")
                wall_s = float(resp.get("wall_s") or 0.0)

                if not rej_content:
                    _log("mine_gold22", f"  [{idx:2d}/{len(pending)}] {pillar}/{gid}: empty content (toks={toks}, fin={fin}, {wall_s:.1f}s) — skipping")
                    skipped += 1
                    continue
                if rej_content == chosen_asst.strip():
                    _log("mine_gold22", f"  [{idx:2d}/{len(pending)}] {pillar}/{gid}: identical to chosen — skipping")
                    skipped += 1
                    continue

                tags = _detect_tags(pillar, chosen_asst, rej_content, fin)
                rej_msgs = prompt_msgs + [
                    {
                        "role": "assistant",
                        "reasoning_content": rej_rc,
                        "content": rej_content,
                    }
                ]
                pair = {
                    "group_id": gid,
                    "pillar": pillar,
                    "rejected_error": ",".join(tags) if tags else "onpolicy_stock_diff",
                    "chosen": chosen_msgs,
                    "rejected": rej_msgs,
                }
                fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
                fout.flush()
                os.fsync(fout.fileno())
                mined_new += 1
                _log(
                    "mine_gold22",
                    f"  [{idx:2d}/{len(pending)}] {pillar}/{gid}: MINED "
                    f"(toks={toks}, fin={fin}, {wall_s:.1f}s, tags={tags or ['diff']})",
                )
    finally:
        _stop_local_mistral5(PORT)

    total_written = len(_read_jsonl(OUT_PATH)) if OUT_PATH.is_file() else 0
    elapsed = time.time() - t_start
    _log(
        "mine_gold22",
        f"DONE in {elapsed/60:.1f} min: mined_new={mined_new} skipped={skipped} total_in_file={total_written} -> {OUT_PATH}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
