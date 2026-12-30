#!/usr/bin/env python3
"""M5 Max Accelerator for Mistral 5 Nano (95B-A7B) v3 Round-2 Iterative On-Policy RPO.

Runs on the local M2 Max orchestrator and drives the 128 GB Apple M5 Max (192.168.71.52):
  Phase A — Reverse-order zero-collision failure mining into the shared
            `mistral5_k57_onpolicy_dpo_v3/mined_rollouts/` dir so M5 Max and M2 Max
            meet in the middle (~2x faster mining!). Atomic `.tmp` -> `os.replace` writes.
  Phase B — Wait for M2 Max (`task-21516`) to emit `onpolicy_dpo_train.jsonl` and
            `onpolicy_dpo_val.jsonl`, then train Recipe B (`v3_m5_sft_merged`: clean K=57
            SFT warmstart + merged v1+v2 pairs, beta=1.0, nll_weight=0.60, lr=1.2e-5,
            steps=32, eval_every=4) directly on M5 Max reusing the synced 2.0 GB cache.
  Phase C — Export Clean-Stock WiSE-FT {0.55, 0.85} locally, sync each to M5 Max, and
            run the matched 8-task 4-pillar gate on M5 Max Sushi (reusing Stock 3/8).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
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

from layerstream.fast_tournament import EvalProtocolSpec, validate_matched_eval_protocol  # noqa: E402
from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora  # noqa: E402
from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    ABL_DIR,
    CANARY_12,
    COMBINED_48,
    M5_HOST,
    _adapter_signature,
    _chat_completion,
    _check_8task_4pillar_gate,
    _compute_gate_verdicts,
    _try_reuse_stock_summary,
)
from run_mistral5_onpolicy_dpo import (  # noqa: E402
    _classify_pillar,
    _read_jsonl,
    _verify_rollout,
)

M5_PORT = 18428
M5_PID = f"/tmp/sushi_m5_mistral5_{M5_PORT}.pid"
M5_LOG = f"/tmp/sushi_m5_mistral5_{M5_PORT}.log"
M5_SUSHI_BIN = "$HOME/.local/share/sushi/v2.0.0-head-z20261227-pr1604-genlora/bin/sushi"
M5_MODEL = "$HOME/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi"
M5_BASE = "/tmp/mistral5_vnext"
M5_CACHE = f"{M5_BASE}/caches/mistral5_K57_fp8_vnext"
M5_ROLLOUT_LORA = f"{M5_BASE}/adapters/v2_wiseft_055"
M5_SFT_WARMSTART = f"{M5_BASE}/adapters/sft_k57_sushi_adapter"

V3_WORK = ABL_DIR / "mistral5_k57_onpolicy_dpo_v3"
V2_WISEFT_055 = ABL_DIR / "mistral5_k57_onpolicy_dpo_v2/wiseft_055"
RECIPE_B_WORK = ABL_DIR / "mistral5_k57_onpolicy_dpo_v3_m5_sft_merged"
STOCK_SUMMARY_PATH = str(ABL_DIR / "mistral5_fast_k63/live_gate/stock/gate_summary.json")


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [m5-mistral5-accel] {msg}", flush=True)


def _stop_m5_mistral5(port: int = M5_PORT) -> None:
    pid_path = f"/tmp/sushi_m5_mistral5_{port}.pid"
    cmd = (
        f"if [ -f {pid_path} ]; then "
        f"  p=$(cat {pid_path} 2>/dev/null || true); "
        f"  if [ -n \"$p\" ] && kill -0 \"$p\" 2>/dev/null; then "
        f"    kill -TERM \"$p\" 2>/dev/null || true; "
        f"    for i in 1 2 3 4 5 6 7 8 9 10; do kill -0 \"$p\" 2>/dev/null || break; sleep 1; done; "
        f"    if kill -0 \"$p\" 2>/dev/null; then kill -KILL \"$p\" 2>/dev/null || true; sleep 1; fi; "
        f"  fi; "
        f"  rm -f {pid_path}; "
        f"fi"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", M5_HOST, cmd], check=False)


def _boot_m5_mistral5(rem_lora: str | None, port: int = M5_PORT) -> tuple[str, str]:
    _stop_m5_mistral5(port)
    time.sleep(3.0)
    pid_path = f"/tmp/sushi_m5_mistral5_{port}.pid"
    log_path = f"/tmp/sushi_m5_mistral5_{port}.log"
    lora_flag = f"--lora {rem_lora}" if rem_lora else ""
    rem_cmd = (
        f"nohup {M5_SUSHI_BIN} --serve --model {M5_MODEL} "
        f"--host 0.0.0.0 --port {port} --no-vision --ctx-size 24576 "
        f"--max-concurrent 1 --memory-budget-gb 64 --prefix-cache-disk off "
        f"--no-update-check --mcp-port 0 {lora_flag} "
        f"> {log_path} 2>&1 < /dev/null & echo $! > {pid_path}"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", M5_HOST, rem_cmd], check=True)
    api_base = f"http://{M5_HOST}:{port}/v1"
    health_url = f"http://{M5_HOST}:{port}/health"
    t0 = time.time()
    while time.time() - t0 < 210.0:
        try:
            with urllib.request.urlopen(health_url, timeout=3.0) as hr:
                if hr.status == 200:
                    with urllib.request.urlopen(f"{api_base}/models", timeout=3.0) as mr:
                        data = json.loads(mr.read().decode("utf-8")).get("data") or []
                        sid = str(data[0]["id"]) if data else "NemoChonk-Nano-95B-A7B-Preview-Sushi"
                        _log(f"M5 Max Mistral 5 Sushi READY at {api_base} (model={sid}, lora={rem_lora})")
                        return api_base, sid
        except Exception:
            pass
        time.sleep(2.5)
    raise RuntimeError(f"M5 Max Mistral 5 Sushi did not become healthy within 210s on {api_base}")


def _phase_a_reverse_mine() -> None:
    mine_dir = V3_WORK / "mined_rollouts"
    mine_dir.mkdir(parents=True, exist_ok=True)
    train_rows = _read_jsonl(COMBINED_48)
    val_rows = _read_jsonl(CANARY_12)
    rollout_sig = _adapter_signature(V2_WISEFT_055)

    # Reverse order: val[11..0] then train[47..0] so we meet M2 Max in the middle.
    work_items: list[tuple[str, int, dict[str, Any]]] = [
        *[("val", i, val_rows[i]) for i in range(len(val_rows) - 1, -1, -1)],
        *[("train", i, train_rows[i]) for i in range(len(train_rows) - 1, -1, -1)],
    ]
    _log(
        f"Phase A: Starting reverse-order mining on M5 Max (rollout_sig={rollout_sig}, "
        f"total_slots={len(work_items)}, shared_dir={mine_dir})"
    )

    api_r, mod_r = _boot_m5_mistral5(M5_ROLLOUT_LORA, port=M5_PORT)
    mined_by_m5 = 0
    skipped = 0
    try:
        for split, idx, row in work_items:
            pillar = _classify_pillar(row, idx, split)
            tid = str(row.get("task_id") or row.get("id") or f"{split}_{idx}")
            msgs = row["messages"]
            prompt_msgs = [{"role": m["role"], "content": m["content"]} for m in msgs[:-1]]
            sig = hashlib.sha256(
                json.dumps(
                    {
                        "adapter_sig": rollout_sig,
                        "split": split,
                        "idx": idx,
                        "tid": tid,
                        "msgs": prompt_msgs,
                        "v": "dpo_mine_v1",
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()[:12]
            cache_p = mine_dir / f"{split}_{idx:02d}_{sig}.json"
            if cache_p.is_file():
                try:
                    loaded = json.loads(cache_p.read_text(encoding="utf-8"))
                    if not loaded.get("infra_error"):
                        skipped += 1
                        continue
                except Exception:
                    pass

            _log(f"Mining {split}[{idx:02d}] {pillar}/{tid} on M5 Max...")
            try:
                gen = _chat_completion(
                    api_r, mod_r, prompt_msgs, max_tokens=6144, reasoning_budget_tokens=1536, timeout_s=480.0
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
                # Double-check right before atomic write in case M2 Max finished it simultaneously.
                if not cache_p.is_file():
                    tmp_p = cache_p.with_suffix(".json.tmp")
                    tmp_p.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp_p, cache_p)
                    mined_by_m5 += 1
            _log(
                f"  {split}[{idx:02d}] {pillar}/{tid}: ok={rec['ok']} infra={rec['infra_error']} "
                f"tok={rec['completion_tokens']} wall={rec['wall_s']}s detail={str(rec['detail'])[:90]}"
            )
    finally:
        _stop_m5_mistral5(M5_PORT)
    _log(f"Phase A COMPLETE: mined_by_m5={mined_by_m5}, skipped_existing={skipped}")


def _phase_b_train_recipe_b() -> Path:
    dpo_train_p = V3_WORK / "onpolicy_dpo_train.jsonl"
    dpo_val_p = V3_WORK / "onpolicy_dpo_val.jsonl"
    _log(f"Phase B: Waiting for M2 Max to emit merged {dpo_train_p.name} and {dpo_val_p.name}...")
    t0 = time.time()
    while time.time() - t0 < 1800.0:
        if (
            dpo_train_p.is_file() and dpo_train_p.stat().st_size > 0
            and dpo_val_p.is_file() and dpo_val_p.stat().st_size > 0
        ):
            break
        time.sleep(5.0)
    else:
        raise TimeoutError(f"Timed out waiting for {dpo_train_p} and {dpo_val_p} after 30m")

    RECIPE_B_WORK.mkdir(parents=True, exist_ok=True)
    rem_work = f"{M5_BASE}/v3_sft_merged"
    rem_data = f"{rem_work}/data"
    rem_run = f"{rem_work}/run_dpo_k57"
    loc_run = RECIPE_B_WORK / "run_dpo_k57"

    subprocess.run(
        ["rsync", "-az", str(dpo_train_p), str(dpo_val_p), f"{M5_HOST}:{rem_data}/"],
        check=True, timeout=60,
    )
    _log("Phase B: Launching Recipe B (v3_m5_sft_merged: SFT warmstart, beta=1.0, nll_weight=0.60, lr=1.2e-5, steps=32) on M5 Max...")
    rem_cmd = (
        f"rm -rf {rem_run} && mkdir -p {rem_run}; "
        "export PYTHONPATH=$HOME/experiments/layerstream/src "
        "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 LAYERSTREAM_CPU_OPTIM=1; "
        "$HOME/experiments/layerstream/.venv/bin/python -m layerstream.cli train "
        f"--model {M5_MODEL} "
        f"--data {rem_data}/onpolicy_dpo_train.jsonl "
        f"--val-data {rem_data}/onpolicy_dpo_val.jsonl "
        f"--output {rem_run} "
        "--backend mlx --objective dpo "
        "--boundary-layer 57 --pin-suffix-layers 15 "
        "--quant-mode mxfp4 "
        "--lora-rank 16 --lora-alpha 32 "
        f"--warmstart-from {M5_SFT_WARMSTART} "
        "--dpo-beta 1.0 --dpo-norm span --span-shares 0.15,0.05,0.80 "
        "--dpo-nll-weight 0.60 --dpo-ref-source stock "
        "--steps 32 --batch-size 1 --grad-accum 2 --lr 1.2e-5 "
        "--max-seq-len 8192 --ce-chunk-tokens 64 "
        f"--cache-dir {M5_CACHE} --cache-dtype fp8 "
        "--save-every 16 --eval-every 4 --eval-engine builtin"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, rem_cmd], check=True)
    loc_run.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-az", "--exclude", "checkpoints", f"{M5_HOST}:{rem_run}/", f"{loc_run}/"],
        check=True, timeout=180,
    )
    st = json.loads((loc_run / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"Recipe B training did not complete: state={st.get('state')!r}")
    _log(f"Phase B COMPLETE: best_val_nll={st.get('best_val_nll')} best_step={st.get('best_step')}")
    return loc_run / "exported_adapters/sushi_adapter"


def _phase_c_gate(src_ad: Path) -> None:
    alphas = [0.55, 0.85]
    gate_dir = RECIPE_B_WORK / "live_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    gate_results: dict[str, Any] = {}
    stock_spec = EvalProtocolSpec(
        arm_name="stock", backend="local-sushi", model_id="mistral5",
        max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048,
    )
    reused_stock = _try_reuse_stock_summary(STOCK_SUMMARY_PATH, "m5-mistral5-accel")
    if reused_stock is not None:
        gate_results["stock"] = reused_stock
    else:
        raise RuntimeError(f"Expected verified Stock 3/8 summary at {STOCK_SUMMARY_PATH}")

    cand_specs = []
    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = RECIPE_B_WORK / f"wiseft_{atag}"
        export_clean_stock_wiseft_qwen4_lora(src_ad, ad_out, alpha)
        cand_specs.append(EvalProtocolSpec(
            arm_name=f"a{atag}", backend="local-sushi", model_id="mistral5",
            max_tokens=8192, reasoning_effort=None, reasoning_budget_tokens=2048,
        ))
    validate_matched_eval_protocol(stock_spec, cand_specs, forbid_reasoning_budget_prosthetic=False)

    for alpha in alphas:
        atag = f"{int(round(alpha * 100)):03d}"
        ad_out = RECIPE_B_WORK / f"wiseft_{atag}"
        rem_ad = f"{M5_BASE}/v3_sft_merged/wiseft_{atag}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
        subprocess.run(["rsync", "-az", f"{ad_out}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)
        api_c, mod_c = _boot_m5_mistral5(rem_ad, port=M5_PORT)
        try:
            gate_results[f"alpha_{atag}"] = _check_8task_4pillar_gate(
                api_c, mod_c, f"mistral5_v3b_m5_a{atag}", gate_dir / f"alpha_{atag}",
                adapter_sig=_adapter_signature(ad_out), max_tokens=8192, reasoning_budget_tokens=2048,
            )
        finally:
            _stop_m5_mistral5(M5_PORT)
        (RECIPE_B_WORK / "gate_comparison.json").write_text(json.dumps(gate_results, indent=2) + "\n", encoding="utf-8")

    verdicts = _compute_gate_verdicts(gate_results)
    out_obj = {"arms": gate_results, "verdicts": verdicts}
    (RECIPE_B_WORK / "gate_comparison.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    _log(f"Phase C GATE COMPLETE! Verdicts: {verdicts}")


def main() -> int:
    _phase_a_reverse_mine()
    src_ad = _phase_b_train_recipe_b()
    _phase_c_gate(src_ad)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
