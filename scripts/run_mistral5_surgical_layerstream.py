#!/usr/bin/env python3
"""Surgical Single-Pillar LayerStream Attribution & Warm-Cache Loop for Mistral 5 Nano (95B-A7B).

Uses LayerStream the exact way it was designed:
  1. Warmstart directly from our verified 4/8 zero-regression winner (`v3a/wiseft_m5_040`).
  2. Build a 12-pair single-pillar dataset (`ane_mil` or `univ_hybrid_objc`, unique `group_id`s
     from the already-cached `v3` train pool -> 0.0s precache, 0.0s Stock ref cache).
  3. Train with `--batch-size 1 --grad-accum 1 --eval-every 1 --steps 12` (1 pair per eval
     window so native `layerstream attribution` isolates individual rows cleanly!).
  4. Run native `layerstream attribution --workspace <ws> --metric code_head_nll` and
     `--metric dpo_margin`; automatically evict any harmful row (`marginal_nll_delta > 0`)
     and re-run purified 12-step training if harmful rows are found.
  5. Gate the full surgical adapter (`alpha=1.00`, i.e. `v3a_wiseft_040 + surgical_delta`
     directly) on `128 GB Apple M5 Max` (~4.5 min/alpha). If `1.00` has a regression, also
     test a 0.50 linear blend between `v3a_wiseft_040` and the surgical adapter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path(
    "/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch"
)
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(DEFAULT_SCRATCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_layerstream_4pillar_ablation_and_eval import (  # noqa: E402
    ABL_DIR,
    LOCAL_PY,
    M5_HOST,
    _adapter_signature,
    _check_8task_4pillar_gate,
    _compute_gate_verdicts,
    _try_reuse_stock_summary,
)
from run_m5_mistral5_v3_accelerator import (  # noqa: E402
    M5_BASE,
    M5_CACHE,
    M5_MODEL,
    M5_PORT,
    STOCK_SUMMARY_PATH,
    _boot_m5_mistral5,
    _stop_m5_mistral5,
)
from run_mistral5_onpolicy_dpo import _read_jsonl  # noqa: E402

V3_WORK = ABL_DIR / "mistral5_k57_onpolicy_dpo_v3"
V3_TRAIN = V3_WORK / "onpolicy_dpo_train.jsonl"
V3_VAL = V3_WORK / "onpolicy_dpo_val.jsonl"
V3_WISEFT_040 = V3_WORK / "wiseft_m5_040"
LOCAL_CACHE = ABL_DIR / "caches/mistral5_K57_fp8_vnext"
LOCAL_MODEL = str(Path.home() / ".sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi")


def _log(tag: str, msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts}] [surgical:{tag}] {msg}", flush=True)


def _select_pillar_pairs(pillar: str, limit: int = 12) -> list[dict[str, Any]]:
    rows = _read_jsonl(V3_TRAIN)
    out: list[dict[str, Any]] = []
    seen_gid: set[str] = set()
    for r in rows:
        if r.get("pillar") != pillar:
            continue
        gid = str(r.get("group_id") or "")
        if gid in seen_gid:
            continue
        seen_gid.add(gid)
        out.append(r)
        if len(out) >= limit:
            break
    if len(out) < 6:
        raise RuntimeError(f"Only found {len(out)} unique {pillar} pairs in {V3_TRAIN}")
    return out


def _blend_adapters(base_ad: Path, target_ad: Path, out_ad: Path, t: float) -> None:
    """Linearly interpolate adapter.safetensors: (1-t)*base + t*target."""
    from safetensors.numpy import load_file, save_file
    out_ad.mkdir(parents=True, exist_ok=True)
    b = load_file(str(base_ad / "adapter.safetensors"))
    a = load_file(str(target_ad / "adapter.safetensors"))
    merged = {}
    for k, va in a.items():
        if k in b and b[k].shape == va.shape:
            merged[k] = ((1.0 - t) * b[k].astype("float32") + t * va.astype("float32")).astype(va.dtype)
        else:
            merged[k] = (t * va.astype("float32")).astype(va.dtype)
    save_file(merged, str(out_ad / "adapter.safetensors"))
    cfg = json.loads((target_ad / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["adapter_sha256"] = hashlib.sha256((out_ad / "adapter.safetensors").read_bytes()).hexdigest()
    cfg["surgical_blend_t"] = t
    (out_ad / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _run_train(
    *,
    host: str,
    run_name: str,
    train_jsonl: Path,
    val_jsonl: Path,
    steps: int,
    lr: float,
    beta: float,
    nll_weight: float,
    tag: str,
) -> tuple[Path, Path]:
    """Returns (local_ws, local_run_dir) where local_run_dir is <local_ws>/runs/<run_name>."""
    local_ws = ABL_DIR / "surgical_ws"
    (local_ws / "runs").mkdir(parents=True, exist_ok=True)
    loc_run = local_ws / "runs" / run_name
    if loc_run.exists():
        shutil.rmtree(loc_run)

    if host == "m5":
        rem_ws = f"{M5_BASE}/ws"
        rem_data = f"{rem_ws}/data"
        rem_run = f"{rem_ws}/runs/{run_name}"
        rem_warm = f"{M5_BASE}/adapters/v3a_wiseft_040"
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ws}/runs {rem_data} {rem_warm}"], check=True)
        subprocess.run(["rsync", "-az", f"{V3_WISEFT_040}/", f"{M5_HOST}:{rem_warm}/"], check=True, timeout=60)
        subprocess.run(["rsync", "-az", str(train_jsonl), str(val_jsonl), f"{M5_HOST}:{rem_data}/"], check=True, timeout=60)
        rem_cmd = (
            f"rm -rf {rem_run} && mkdir -p {rem_run}; "
            "export PYTHONPATH=$HOME/experiments/layerstream/src "
            "LAYERSTREAM_STQ_FUSED=1 LAYERSTREAM_NEON_CODEC=1 LAYERSTREAM_PREFETCH_CACHE=1 LAYERSTREAM_CPU_OPTIM=1; "
            "$HOME/experiments/layerstream/.venv/bin/python -m layerstream.cli train "
            f"--model {M5_MODEL} "
            f"--data {rem_data}/{train_jsonl.name} "
            f"--val-data {rem_data}/{val_jsonl.name} "
            f"--output {rem_run} "
            "--backend mlx --objective dpo "
            "--boundary-layer 57 --pin-suffix-layers 15 "
            "--quant-mode mxfp4 --lora-rank 16 --lora-alpha 32 "
            f"--warmstart-from {rem_warm} "
            f"--dpo-beta {beta} --dpo-norm span --span-shares 0.15,0.05,0.80 "
            f"--dpo-nll-weight {nll_weight} --dpo-ref-source stock "
            f"--steps {steps} --batch-size 1 --grad-accum 1 --lr {lr} "
            "--max-seq-len 8192 --ce-chunk-tokens 64 "
            f"--cache-dir {M5_CACHE} --cache-dtype fp8 "
            f"--save-every {steps} --eval-every 1 --eval-engine builtin"
        )
        _log(tag, f"Launching {run_name} on M5 Max (steps={steps}, bs=1, ga=1, eval_every=1, beta={beta}, nll_w={nll_weight}, lr={lr})...")
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, rem_cmd], check=True)
        loc_run.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-az", "--exclude", "checkpoints", f"{M5_HOST}:{rem_run}/", f"{loc_run}/"], check=True, timeout=180)
    else:
        loc_run.mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "LAYERSTREAM_STQ_FUSED": "1",
            "LAYERSTREAM_NEON_CODEC": "1",
            "LAYERSTREAM_PREFETCH_CACHE": "1",
            "LAYERSTREAM_CPU_OPTIM": "1",
        }
        cmd = [
            LOCAL_PY, "-m", "layerstream.cli", "train",
            "--model", LOCAL_MODEL,
            "--data", str(train_jsonl),
            "--val-data", str(val_jsonl),
            "--output", str(loc_run),
            "--backend", "mlx", "--objective", "dpo",
            "--boundary-layer", "57", "--pin-suffix-layers", "15",
            "--quant-mode", "mxfp4", "--lora-rank", "16", "--lora-alpha", "32",
            "--warmstart-from", str(V3_WISEFT_040),
            "--dpo-beta", str(beta), "--dpo-norm", "span", "--span-shares", "0.15,0.05,0.80",
            "--dpo-nll-weight", str(nll_weight), "--dpo-ref-source", "stock",
            "--steps", str(steps), "--batch-size", "1", "--grad-accum", "1", "--lr", str(lr),
            "--max-seq-len", "8192", "--ce-chunk-tokens", "64",
            "--cache-dir", str(LOCAL_CACHE), "--cache-dtype", "fp8",
            "--save-every", str(steps), "--eval-every", "1", "--eval-engine", "builtin",
        ]
        _log(tag, f"Launching {run_name} locally on M2 Max (steps={steps}, bs=1, ga=1, eval_every=1, beta={beta}, nll_w={nll_weight}, lr={lr})...")
        subprocess.run(cmd, env=env, check=True)

    st = json.loads((loc_run / "status.json").read_text(encoding="utf-8"))
    if st.get("state") != "completed":
        raise RuntimeError(f"{run_name} did not complete: state={st.get('state')!r}")
    _log(tag, f"{run_name} COMPLETE: best_val_nll={st.get('best_val_nll')} best_step={st.get('best_step')}")
    return local_ws, loc_run


def _run_native_attribution(local_ws: Path, loc_run: Path, train_rows: list[dict[str, Any]], tag: str) -> tuple[dict[str, Any], set[int]]:
    """Run native `layerstream attribution --workspace <local_ws>` and map harmful keys to train indices."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    reports: dict[str, Any] = {}
    for metric in ("code_head_nll", "dpo_margin"):
        cp = subprocess.run(
            [LOCAL_PY, "-m", "layerstream.cli", "attribution", str(loc_run), "--workspace", str(local_ws), "--metric", metric],
            env=env, capture_output=True, text=True, timeout=60,
        )
        if cp.returncode != 0 or not cp.stdout.strip():
            _log(tag, f"Attribution ({metric}) rc={cp.returncode} err={cp.stderr[:200]} out={cp.stdout[:200]}")
            continue
        data = json.loads(cp.stdout)
        (loc_run / f"attribution_{metric}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        reports[metric] = data
        er = data.get("example_ranking") or {}
        harm = er.get("harmful") or []
        help_ = er.get("helpful") or []
        _log(tag, f"Native attribution ({metric}): harmful={len(harm)}, helpful={len(help_)}")
        for r in harm[:5]:
            _log(tag, f"  HARMFUL: delta={r.get('marginal_nll_delta',0):+.5f} exp={r.get('exposures')} key={str(r.get('key',''))[:16]}")
        for r in help_[:5]:
            _log(tag, f"  HELPFUL: delta={r.get('marginal_nll_delta',0):+.5f} exp={r.get('exposures')} key={str(r.get('key',''))[:16]}")

    # Map harmful pair keys back to train_rows indices via marginal_metric_delta > 0
    harmful_keys = {
        str(r.get("key") or "")
        for r in ((reports.get("code_head_nll") or {}).get("example_ranking") or {}).get("harmful") or []
        if float(r.get("marginal_metric_delta", r.get("marginal_nll_delta", 0.0)) or 0.0) > 0.0
    }
    harmful_indices: set[int] = set()
    if harmful_keys:
        evs = [json.loads(ln) for ln in (loc_run / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Check previews/train_step events for row_pair_<i> -> key mapping
        for ev in evs:
            if ev.get("event") == "train_step":
                keys = ev.get("pair_keys") or ev.get("example_keys") or []
                idxs = ev.get("example_indices") or ev.get("indices") or []
                for k, idx in zip(keys, idxs):
                    if str(k) in harmful_keys and isinstance(idx, int) and 0 <= idx < len(train_rows):
                        harmful_indices.add(idx)
    return reports, harmful_indices


def _gate_on_m5(adapter_dir: Path, work_dir: Path, tag: str) -> dict[str, Any]:
    gate_dir = work_dir / "live_gate_m5"
    gate_dir.mkdir(parents=True, exist_ok=True)
    gate_results: dict[str, Any] = {"stock": _try_reuse_stock_summary(STOCK_SUMMARY_PATH, f"surgical-{tag}")}

    # Test 1.00 (full surgical delta on top of v3a_wiseft_040) via clean Sushi export (sets arch=mistral5)
    from layerstream.zero_regression_gate import export_clean_stock_wiseft_qwen4_lora
    ad_100 = work_dir / "surgical_sushi_100"
    export_clean_stock_wiseft_qwen4_lora(adapter_dir, ad_100, 1.0)
    for label, ad_local in (("surgical_100", ad_100),):
        rem_ad = f"{M5_BASE}/ws/gate/{tag}_{label}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
        subprocess.run(["rsync", "-az", f"{ad_local}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)
        api_c, mod_c = _boot_m5_mistral5(rem_ad, port=M5_PORT)
        try:
            gate_results[label] = _check_8task_4pillar_gate(
                api_c, mod_c, f"mistral5_{tag}_{label}", gate_dir / label,
                adapter_sig=_adapter_signature(ad_local), max_tokens=8192, reasoning_budget_tokens=2048,
            )
        finally:
            _stop_m5_mistral5(M5_PORT)
        verdicts = _compute_gate_verdicts(gate_results)
        (work_dir / "gate_comparison.json").write_text(json.dumps({"arms": gate_results, "verdicts": verdicts}, indent=2) + "\n", encoding="utf-8")
        _log(tag, f"Gate {label}: passed={gate_results[label]['passed']}/8 per_pillar={gate_results[label]['per_pillar_passed']} verdict={verdicts.get(label)}")

    # If surgical_100 had any regression, also test 0.50 blend between v3a_wiseft_040 and surgical_100
    v100 = _compute_gate_verdicts(gate_results).get("surgical_100") or {}
    if v100.get("regressions"):
        blend_ad = work_dir / "surgical_blend_050"
        _blend_adapters(V3_WISEFT_040, adapter_dir, blend_ad, t=0.50)
        rem_ad = f"{M5_BASE}/ws/gate/{tag}_blend050"
        subprocess.run(["ssh", "-o", "BatchMode=yes", M5_HOST, f"mkdir -p {rem_ad}"], check=True)
        subprocess.run(["rsync", "-az", f"{blend_ad}/", f"{M5_HOST}:{rem_ad}/"], check=True, timeout=60)
        api_c, mod_c = _boot_m5_mistral5(rem_ad, port=M5_PORT)
        try:
            gate_results["blend_050"] = _check_8task_4pillar_gate(
                api_c, mod_c, f"mistral5_{tag}_blend050", gate_dir / "blend_050",
                adapter_sig=_adapter_signature(blend_ad), max_tokens=8192, reasoning_budget_tokens=2048,
            )
        finally:
            _stop_m5_mistral5(M5_PORT)
        verdicts = _compute_gate_verdicts(gate_results)
        (work_dir / "gate_comparison.json").write_text(json.dumps({"arms": gate_results, "verdicts": verdicts}, indent=2) + "\n", encoding="utf-8")
        _log(tag, f"Gate blend_050: passed={gate_results['blend_050']['passed']}/8 per_pillar={gate_results['blend_050']['per_pillar_passed']} verdict={verdicts.get('blend_050')}")

    return _compute_gate_verdicts(gate_results)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pillar", required=True, choices=("ane_mil", "univ_hybrid_objc"))
    ap.add_argument("--host", default="m5", choices=("m5", "local"))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--beta", type=float, default=1.2)
    ap.add_argument("--nll-weight", type=float, default=0.60)
    ap.add_argument("--no-gate", action="store_true")
    args = ap.parse_args()

    tag = f"{args.pillar}_{args.host}"
    data_dir = ABL_DIR / "surgical_ws/data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pairs = _select_pillar_pairs(args.pillar, limit=12)
    train_p = data_dir / f"surgical_{args.pillar}_12.jsonl"
    train_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs), encoding="utf-8")
    _log(tag, f"Prepared {len(pairs)} unique {args.pillar} pairs -> {train_p}")

    run_name = f"surgical_{args.pillar}_s{args.steps}"
    local_ws, loc_run = _run_train(
        host=args.host,
        run_name=run_name,
        train_jsonl=train_p,
        val_jsonl=V3_VAL,
        steps=args.steps,
        lr=args.lr,
        beta=args.beta,
        nll_weight=args.nll_weight,
        tag=tag,
    )
    _, harmful_idxs = _run_native_attribution(local_ws, loc_run, pairs, tag)

    best_run = loc_run
    if harmful_idxs and (len(pairs) - len(harmful_idxs)) >= 6:
        purified = [r for i, r in enumerate(pairs) if i not in harmful_idxs]
        pur_p = data_dir / f"surgical_{args.pillar}_purified.jsonl"
        pur_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in purified), encoding="utf-8")
        _log(tag, f"Evicted {len(harmful_idxs)} harmful rows via native LayerStream attribution -> re-running purified ({len(purified)} pairs)...")
        _, best_run = _run_train(
            host=args.host,
            run_name=f"{run_name}_purified",
            train_jsonl=pur_p,
            val_jsonl=V3_VAL,
            steps=args.steps,
            lr=args.lr,
            beta=args.beta,
            nll_weight=args.nll_weight,
            tag=tag,
        )
        _run_native_attribution(local_ws, best_run, purified, f"{tag}_pur")

    if not args.no_gate:
        verdicts = _gate_on_m5(best_run / "exported_adapters/sushi_adapter", best_run, tag)
        _log(tag, f"ALL DONE! Gate verdicts: {verdicts}")
    else:
        _log(tag, f"Training + native attribution DONE (--no-gate): adapter at {best_run / 'exported_adapters/sushi_adapter'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
