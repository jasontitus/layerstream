#!/usr/bin/env python3
"""Prepare & Fail-Closed-Validate Stage-5 Training Datasets and Warm-Start Guards for BOTH:
  1. `Mistral 5 Nano (95B-A7B)` (`Tekken v15` Fixed-Share Span Loss JSONL splits for `LayerStream` `K=57` on `64 GB Apple M2 Max`)
  2. `DeepSeek-V4.1-Flash-1214` (`TurnEncoder` B20 Stage-5 JSONL, warm-starting from Stage-4 `step-000112` / `stage4_step=64` on `128 GB Apple M5 Max`)

Hardened against all adversarial review findings:
  - Hard `$0.00` local-only enforcement: fails closed on any non-local / non-LAN API base unless `--allow-paid-cloud` is passed.
  - Zero hardcoded personal LAN IPs or hostnames in committed code.
  - 5-suite decontamination firewall (`dev40`, `val_m4_20`, `val_m3_36`, `cpu_xray_holdout_12`, AND
    `benchmarks/holdout_anemll_nax_apple7_12/holdout_anemll_nax_apple7_12.jsonl` — indexing BOTH `baseline_code` and
    `reference_champion_code`, enforcing `>= 120` unique protected IDs unless `--allow-partial-holdouts-for-test` is passed).
  - Handles real `LoopSFT` / `loop_export_sushi.py` Stage-4 checkpoints (`state.json["global_step"] == 112` or
    `loop.json["source"]["step"] == 64` with `stage4` provenance while blocking tainted `Stage-3`).
  - Resolves real `Mistral 5 Nano (95B-A7B)` `Tekken v15` tokenizer (`~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/tekken.json`)
    and validates 100% of `mistral_train + mistral_val` rows (`max_seq_len=16384`, `tools` preserved).
  - Stratified domain replay deduplicated against `val_gids | fresh_gids`, preserving all 12 singleton idioms in
    `mistral5_stage5_train` when replay validation groups are available, decorrelating `reasoning_effort` from turn count,
    and honoring `--preflight-only` without mutating `--out-dir`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any
import urllib.parse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from layerstream.xray_ir import (  # noqa: E402
    SEALED_EVAL_IDS,
    build_protected_8gram_index,
    code_8gram_containment,
    extract_primary_symbols,
)

EXPECTED_DS1214_CORE_LAYERS = list(range(24, 36))
EXPECTED_DS1214_CODA_LAYERS = [36, 37]
EXPECTED_DS1214_SITES = frozenset({"wq_a", "wq_b", "wkv", "wo_a", "wo_b", "shexp_w1", "shexp_w2", "shexp_w3"})
EXPECTED_DS1214_RANK = 16
DEFAULT_TEKKEN_CANDIDATES: tuple[str, ...] = (
    "~/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/tekken.json",
    "~/.sushi/models/mistral-5-nano/tekken.json",
)
CPUX_PREFIX_STRIP_RE = re.compile(r"^(?:m4_)?(?:cpux|mx|metal|s5)_(?:[a-z0-9]+_)?(?:r\d+_)?", re.IGNORECASE)


def canonical_task_stem(task_id: str) -> str:
    base = (task_id or "").split("@")[0].split("__")[0].strip()
    stripped = CPUX_PREFIX_STRIP_RE.sub("", base)
    stripped = re.sub(r"^nsdata_", "", stripped, flags=re.IGNORECASE)
    return (stripped or base).lower()


def resolve_default_tekken_path(explicit: Path | None) -> Path | None:
    if explicit is not None:
        exp = explicit.expanduser()
        if exp.is_file():
            return exp
    for cand in DEFAULT_TEKKEN_CANDIDATES:
        p = Path(cand).expanduser()
        if p.is_file():
            return p
    return explicit.expanduser() if explicit is not None else None


def assert_local_endpoint_only(api_base: str, *, allow_paid_cloud: bool = False) -> None:
    """Fail closed on external paid cloud URLs unless `--allow-paid-cloud` is explicitly passed after user approval."""
    if not api_base:
        return
    import ipaddress
    parsed = urllib.parse.urlparse(api_base)
    if parsed.scheme not in ("http", "https"):
        raise RuntimeError(f"ZERO-SPEND GUARD BLOCKED unsupported URL scheme in {api_base!r}")
    host = (parsed.hostname or "").strip("[]").lower()
    is_local = False
    if host == "localhost":
        is_local = True
    elif re.fullmatch(r"[a-z][a-z0-9-]*(?:\.[a-z0-9-]+)*\.local", host):
        is_local = True
    else:
        try:
            ip = ipaddress.ip_address(host)
            is_local = bool(ip.is_loopback or ip.is_private)
        except ValueError:
            is_local = False
    if not is_local and not allow_paid_cloud:
        raise RuntimeError(
            f"ZERO-SPEND GUARD BLOCKED external endpoint {api_base!r}: pass a local/LAN Sushi or mlx-serve URL "
            "(or explicit --allow-paid-cloud only after user cost approval)."
        )


def verify_ds1214_stage4_warmstart(
    warmstart_dir: Path,
    *,
    expected_global_step: int = 112,
    expected_stage4_local_step: int = 64,
) -> dict[str, Any]:
    """Verify Stage-4 (`global_step == 112` or Stage-4 `local_step == 64`) warmstart while blocking tainted Stage-3."""
    ws = warmstart_dir.expanduser().resolve()
    low = str(ws).lower()
    if "stage3" in low or "step-000072" in low or "s072" in low:
        raise RuntimeError(f"BLOCKED: Never warm-start DeepSeek-V4.1-Flash-1214 from tainted Stage-3 ({ws})!")
    if not ws.is_dir():
        raise FileNotFoundError(f"Missing DeepSeek-V4.1-Flash-1214 Stage-4 warmstart directory: {ws}")

    if (ws / "loop.json").is_file():
        lj = json.loads((ws / "loop.json").read_text(encoding="utf-8"))
        src = lj.get("source") or {}
        src_str = str(src.get("source") or "").lower()
        if "stage3" in src_str or "step-000072" in src_str or "s072" in src_str:
            raise RuntimeError(f"BLOCKED: Warmstart loop.json traces back to tainted Stage-3: {src}")
        step = int(src.get("step") or 0)
        g_step = int(src.get("global_step") or 0)
        has_stage4_tag = ("stage4" in low) or ("stage4" in src_str) or ("s4" in low)
        step_ok = (
            g_step == expected_global_step
            or step == expected_global_step
            or (step == expected_stage4_local_step and has_stage4_tag)
        )
        if not step_ok:
            raise RuntimeError(
                f"BLOCKED: Warmstart loop.json step={step} (global_step={g_step}) != expected Stage-4 "
                f"global_step={expected_global_step} / stage4_local_step={expected_stage4_local_step}"
            )
        if "lora_rank" in lj and int(lj["lora_rank"]) != EXPECTED_DS1214_RANK:
            raise ValueError(f"Warmstart lora_rank={lj['lora_rank']} != {EXPECTED_DS1214_RANK}")
        for part, exp_layers in (("core", EXPECTED_DS1214_CORE_LAYERS), ("coda", EXPECTED_DS1214_CODA_LAYERS)):
            ad_dir = ws / part
            acfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
            st_p = ad_dir / "adapter.safetensors"
            sha = hashlib.sha256(st_p.read_bytes()).hexdigest()
            if sha != acfg.get("adapter_sha256") or sha != lj["adapters"][part]["adapter_sha256"]:
                raise ValueError(f"SHA-256 mismatch in Stage-4 `{part}` adapter at {st_p}")
            if "adapter_layers" in acfg and [int(x) for x in acfg["adapter_layers"]] != exp_layers:
                raise ValueError(f"Stage-4 `{part}` layers {acfg['adapter_layers']} != expected {exp_layers}")
            if "rank" in acfg and int(acfg["rank"]) != EXPECTED_DS1214_RANK:
                raise ValueError(f"Stage-4 `{part}` rank {acfg['rank']} != {EXPECTED_DS1214_RANK}")
            if "targets" in acfg and frozenset(acfg["targets"]) != EXPECTED_DS1214_SITES:
                raise ValueError(f"Stage-4 `{part}` targets mismatch: {acfg['targets']}")
        return {"kind": "sushi_export", "step": step, "global_step": g_step or expected_global_step, "path": str(ws)}

    state_meta: dict[str, Any] = {}
    if (ws / "state.json").is_file():
        state_meta = json.loads((ws / "state.json").read_text(encoding="utf-8"))
        if int(state_meta.get("stage") or 4) == 3:
            raise RuntimeError(f"BLOCKED: Trainer state.json reports tainted stage=3 at {ws}")

    ldir = ws if (ws / "loop_config.json").is_file() else (ws / "loop")
    if (ldir / "loop_config.json").is_file():
        lcfg = json.loads((ldir / "loop_config.json").read_text(encoding="utf-8"))
        step = int((lcfg.get("training") or {}).get("step") or 0)
        g_step = int(state_meta.get("global_step") or 0)
        has_stage4_tag = (int(state_meta.get("stage") or 0) == 4) or ("stage4" in low)
        if not (
            g_step == expected_global_step
            or step == expected_global_step
            or (step == expected_stage4_local_step and has_stage4_tag)
        ):
            raise RuntimeError(
                f"BLOCKED: Warmstart trainer ckpt step={step} (state global_step={g_step}) != expected "
                f"{expected_global_step} / {expected_stage4_local_step}"
            )
        return {"kind": "trainer_ckpt", "step": step, "global_step": g_step or expected_global_step, "path": str(ws)}

    raise FileNotFoundError(f"Invalid warmstart directory (missing loop.json or loop_config.json): {ws}")


def _extract_code_blocks(messages: list[dict[str, Any]]) -> list[str]:
    fence_re = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
    blocks: list[str] = []
    for m in messages:
        content = str(m.get("content") or "")
        for tag, body in fence_re.findall(content):
            if tag.strip().lower() not in ("json", "jsonl") and body.strip():
                blocks.append(body.strip())
    return blocks


def prepare_stage5_datasets(
    *,
    fresh_messages_jsonl: Path,
    holdout12_jsonl: Path,
    historical_holdouts: list[Path],
    replay_mistral_jsonl: Path | None,
    replay_ds1214_jsonl: Path | None,
    out_dir: Path,
    replay_ratio: float = 0.65,
    seed: int = 20261223,
    tekken_path: Path | None = None,
    require_tekken: bool = False,
    require_full_5suite_holdouts: bool = False,
    require_replay: bool = False,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Validate 5-suite decontamination and assemble Stage-5 train/val splits for Mistral 5 & DeepSeek-V4.1-Flash-1214."""
    if not fresh_messages_jsonl.is_file():
        raise FileNotFoundError(f"Missing fresh Stage-5 messages JSONL: {fresh_messages_jsonl}")
    if not holdout12_jsonl.is_file():
        raise FileNotFoundError(f"Missing sealed holdout_anemll_nax_apple7_12 JSONL: {holdout12_jsonl}")
    if not (holdout12_jsonl.parent / "DO_NOT_TRAIN_HOLDOUT.json").is_file():
        raise RuntimeError(f"Missing DO_NOT_TRAIN_HOLDOUT.json sentinel in {holdout12_jsonl.parent}!")

    existing_hist = [p for p in historical_holdouts if p.is_file()]
    if require_full_5suite_holdouts and len(existing_hist) < 4:
        raise RuntimeError(
            f"FAIL-CLOSED 5-SUITE GATE: Expected all 4 historical holdout JSONLs + holdout12 (5 total), found {len(existing_hist) + 1}!"
        )
    all_holdout_files = [*existing_hist, holdout12_jsonl]
    holdout12_8grams = build_protected_8gram_index([holdout12_jsonl])
    all_8grams = build_protected_8gram_index(all_holdout_files)
    if not holdout12_8grams or not all_8grams:
        raise RuntimeError("Fail-closed error: empty protected 8-gram index!")

    seen_holdout_ids: set[str] = set()
    protected_prompt_shas: set[str] = set()
    for hp in all_holdout_files:
        for ln in hp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("task_id", "id", "function_name"):
                hid = str(r.get(k) or "").strip()
                if hid:
                    seen_holdout_ids.add(hid)
                    seen_holdout_ids.add(canonical_task_stem(hid))
            if isinstance(r.get("prompt_sha256"), str) and r["prompt_sha256"]:
                protected_prompt_shas.add(r["prompt_sha256"])
    if (require_full_5suite_holdouts or len(existing_hist) == 4) and len(seen_holdout_ids) < 120:
        raise RuntimeError(f"Expected >= 120 unique protected holdout IDs across 5 suites, got {len(seen_holdout_ids)}")

    def _audit_row_decontam(row: dict[str, Any], *, is_fresh: bool) -> tuple[float, float]:
        tid = str(row.get("task_id") or row.get("id") or "").strip()
        base_tid = tid.split("__")[0].split("@")[0]
        stem_tid = canonical_task_stem(tid)
        if (
            tid in SEALED_EVAL_IDS
            or base_tid in SEALED_EVAL_IDS
            or stem_tid in SEALED_EVAL_IDS
            or tid in seen_holdout_ids
            or base_tid in seen_holdout_ids
            or stem_tid in seen_holdout_ids
        ):
            raise RuntimeError(f"CONTAMINATION BLOCKED: task_id {tid!r} is in sealed holdouts!")
        msgs = row.get("messages") or []
        p_msgs = [m for m in msgs[:2] if m.get("role") in ("system", "user")]
        if p_msgs:
            p_sha = hashlib.sha256(json.dumps(p_msgs, sort_keys=True).encode("utf-8")).hexdigest()
            if p_sha in protected_prompt_shas:
                raise RuntimeError(f"CONTAMINATION BLOCKED: prompt_sha256 of {tid!r} matches a sealed holdout!")
        row_ov12 = 0.0
        row_ova = 0.0
        for blk in _extract_code_blocks(msgs):
            for sym in extract_primary_symbols(blk):
                if sym in SEALED_EVAL_IDS or sym in seen_holdout_ids:
                    raise RuntimeError(f"CONTAMINATION BLOCKED: symbol {sym!r} in {tid} matches sealed holdout!")
            ov12 = code_8gram_containment(blk, holdout12_8grams)
            ova = code_8gram_containment(blk, all_8grams)
            row_ov12 = max(row_ov12, ov12)
            row_ova = max(row_ova, ova)
            if ov12 > 0.25:
                raise RuntimeError(f"CONTAMINATION BLOCKED: {tid} has {ov12:.3f} > 0.25 overlap with holdout12!")
            if ova > 0.40:
                raise RuntimeError(f"CONTAMINATION BLOCKED: {tid} has {ova:.3f} > 0.40 overlap with sealed holdouts!")
        if is_fresh:
            asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
            if not asst_msgs:
                raise ValueError(f"Row {tid} has zero assistant turns!")
            for prev_a in asst_msgs[:-1]:
                if prev_a.get("supervise") is not False or prev_a.get("reasoning_content"):
                    raise ValueError(f"2-turn row {tid} Turn-1 draft must have supervise=False and empty reasoning_content!")
            if asst_msgs[-1].get("supervise") is not True:
                asst_msgs[-1]["supervise"] = True
        return row_ov12, row_ova

    fresh_rows: list[dict[str, Any]] = []
    max_ov_new = 0.0
    max_ov_all = 0.0
    for ln in fresh_messages_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        ov12, ova = _audit_row_decontam(row, is_fresh=True)
        max_ov_new = max(max_ov_new, ov12)
        max_ov_all = max(max_ov_all, ova)
        fresh_rows.append(row)

    fresh_gids = {str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or ""))) for r in fresh_rows}
    rng = random.Random(seed)

    def _load_stratified_replay(path: Path | None, target_n: int, excluded_gids: set[str]) -> list[dict[str, Any]]:
        if path is None or not path.is_file():
            if require_replay:
                raise FileNotFoundError(f"FAIL-CLOSED REPLAY GATE: Missing required replay JSONL: {path}")
            return []
        if target_n <= 0:
            return []
        by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            gid = str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or "")))
            if gid in excluded_gids:
                continue
            try:
                _audit_row_decontam(r, is_fresh=False)
            except RuntimeError:
                continue
            by_dom[str(r.get("domain") or "other")].append(r)
        for dom in by_dom:
            rng.shuffle(by_dom[dom])
        selected: list[dict[str, Any]] = []
        max_len = max((len(v) for v in by_dom.values()), default=0)
        for i in range(max_len):
            for dom in sorted(by_dom):
                if i < len(by_dom[dom]) and len(selected) < target_n:
                    selected.append(by_dom[dom][i])
        return selected

    target_replay_n = int(round(len(fresh_rows) * (replay_ratio / max(1e-6, 1.0 - replay_ratio))))
    m5_replay_all = _load_stratified_replay(replay_mistral_jsonl, target_replay_n + 6, fresh_gids)

    # Keep ALL 12 fresh singleton idioms in `mistral5_stage5_train` when replay is present (carving val from replay groups);
    # when running fresh-only smoke tests without replay, hold out 2 disjoint fresh groups for val.
    val_gids: set[str] = set()
    mistral_train: list[dict[str, Any]] = []
    mistral_val: list[dict[str, Any]] = []

    if m5_replay_all:
        replay_gids = sorted({str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or ""))) for r in m5_replay_all})
        val_gids.update(replay_gids[: min(4, max(1, len(replay_gids) // 8))])
        m5_replay_train = [
            r for r in m5_replay_all
            if str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or ""))) not in val_gids
        ][:target_replay_n]
        m5_replay_val = [
            dict(r, reasoning_effort="high", stage5_source="stage_next_replay_val")
            for r in m5_replay_all
            if str(r.get("group_id") or canonical_task_stem(str(r.get("task_id") or ""))) in val_gids
        ]
        mistral_val.extend(m5_replay_val)
    else:
        m5_replay_train = []
        fresh_gids_metal = sorted({r["group_id"] for r in fresh_rows if "metal" in str(r.get("raw_domain") or r.get("domain"))})
        fresh_gids_cpu = sorted({r["group_id"] for r in fresh_rows if "metal" not in str(r.get("raw_domain") or r.get("domain"))})
        if len(fresh_gids_metal) >= 4:
            val_gids.add(fresh_gids_metal[0])
        if len(fresh_gids_cpu) >= 3:
            val_gids.add(fresh_gids_cpu[0])

    ds_replay = _load_stratified_replay(replay_ds1214_jsonl, target_replay_n, fresh_gids | val_gids)

    for r in fresh_rows:
        in_val = r["group_id"] in val_gids
        # Decorrelate `reasoning_effort` from turn count by hashing `(group_id, turns)` (`75% high / 25% low` across both 1-turn & 2-turn)
        eff_hash = int(hashlib.sha256(f"{seed}:{r['group_id']}:{r.get('turns', 1)}".encode()).hexdigest()[:8], 16)
        effort = "high" if in_val else ("low" if (eff_hash % 4 == 0) else "high")
        mr = dict(r, reasoning_effort=effort, stage5_source="fresh_anemll_nax_apple7")
        if in_val:
            mistral_val.append(mr)
        else:
            mistral_train.append(mr)
    for r in m5_replay_train:
        mistral_train.append(dict(r, stage5_source="stage_next_replay"))

    ds1214_train = [dict(r, stage5_source="fresh_anemll_nax_apple7") for r in fresh_rows] + [
        dict(r, stage5_source="stage4_replay") for r in ds_replay
    ]
    rng.shuffle(mistral_train)
    rng.shuffle(ds1214_train)

    resolved_tekken = resolve_default_tekken_path(tekken_path)
    tekken_verified = False
    if resolved_tekken is not None and resolved_tekken.is_file():
        from layerstream.mistral5_tekken import TekkenV15Tokenizer

        tok = TekkenV15Tokenizer.from_file(resolved_tekken)
        for mr in mistral_train + mistral_val:
            row_tools = mr.get("tools") if isinstance(mr.get("tools"), list) else None
            is_tool_row = bool(mr.get("has_tools")) or bool(row_tools)
            enc = tok.encode_chat_for_sft(
                mr["messages"],
                reasoning_effort=str(mr.get("reasoning_effort") or "high"),
                max_seq_len=16384,
                tools=row_tools,
            )
            if enc["truncated"] or enc["code_tokens"] < 16 or (not is_tool_row and enc["stop_think_tokens"] != 1):
                raise RuntimeError(f"Tekken v15 encoding gate failed on {mr.get('id')}: {enc}")
        tekken_verified = True
    elif require_tekken:
        raise FileNotFoundError(f"FAIL-CLOSED TEKKEN GATE: Missing Tekken v15 tokenizer at {resolved_tekken}")

    m5_tr_p = out_dir / "mistral5_stage5_train.jsonl"
    m5_va_p = out_dir / "mistral5_stage5_val.jsonl"
    ds_tr_p = out_dir / "ds1214_stage5_train.jsonl"
    manifest_p = out_dir / "stage5_prep_manifest.json"

    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        m5_tr_p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in mistral_train), encoding="utf-8")
        m5_va_p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in mistral_val), encoding="utf-8")
        ds_tr_p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ds1214_train), encoding="utf-8")

    manifest = {
        "schema": "xray.stage5_prep.v2",
        "preflight_only": not write_outputs,
        "holdout_suites_checked": len(all_holdout_files),
        "protected_holdout_ids_seen": len(seen_holdout_ids),
        "protected_8grams_count": len(all_8grams),
        "max_8gram_overlap_vs_holdout12": round(max_ov_new, 4),
        "max_8gram_overlap_vs_all_holdouts": round(max_ov_all, 4),
        "tekken_v15_verified": tekken_verified,
        "tekken_path_used": str(resolved_tekken) if (resolved_tekken and resolved_tekken.is_file()) else None,
        "fresh_rows_count": len(fresh_rows),
        "mistral5_stage5_train": {
            "path": str(m5_tr_p),
            "rows": len(mistral_train),
            "fresh_rows": sum(1 for r in mistral_train if r.get("stage5_source") == "fresh_anemll_nax_apple7"),
            "replay_rows": len(m5_replay_train),
            "by_domain": dict(sorted(Counter(str(r.get("domain")) for r in mistral_train).items())),
            "by_reasoning_effort": dict(sorted(Counter(str(r.get("reasoning_effort")) for r in mistral_train).items())),
        },
        "mistral5_stage5_val": {
            "path": str(m5_va_p),
            "rows": len(mistral_val),
            "val_group_ids": sorted(val_gids),
        },
        "ds1214_stage5_train": {
            "path": str(ds_tr_p),
            "rows": len(ds1214_train),
            "fresh_rows": len(fresh_rows),
            "replay_rows": len(ds_replay),
            "by_domain": dict(sorted(Counter(str(r.get("domain")) for r in ds1214_train).items())),
        },
    }
    if write_outputs:
        manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare & validate Stage-5 training splits for Mistral 5 Nano (95B-A7B) and DeepSeek-V4.1-Flash-1214.")
    parser.add_argument(
        "--fresh-messages",
        type=Path,
        default=REPO_ROOT / "data" / "xray_anemll_nax_apple7_train_messages.jsonl",
    )
    parser.add_argument(
        "--holdout12",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "holdout_anemll_nax_apple7_12" / "holdout_anemll_nax_apple7_12.jsonl",
    )
    parser.add_argument("--historical-holdout-dir", type=Path, default=None)
    parser.add_argument("--replay-mistral-jsonl", type=Path, default=None)
    parser.add_argument("--replay-ds1214-jsonl", type=Path, default=None)
    parser.add_argument("--tekken-path", type=Path, default=None)
    parser.add_argument("--require-tekken", action="store_true")
    parser.add_argument("--allow-partial-holdouts-for-test", action="store_true")
    parser.add_argument("--require-replay", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "stage5_prepared")
    parser.add_argument("--verify-ds1214-warmstart", type=Path, default=None)
    parser.add_argument("--expected-ds1214-step", type=int, default=112)
    parser.add_argument("--api-base", type=str, default="http://127.0.0.1:18422/v1")
    parser.add_argument("--allow-paid-cloud", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    assert_local_endpoint_only(args.api_base, allow_paid_cloud=args.allow_paid_cloud)

    if args.verify_ds1214_warmstart is not None:
        ws_res = verify_ds1214_stage4_warmstart(
            args.verify_ds1214_warmstart, expected_global_step=args.expected_ds1214_step
        )
        print(json.dumps({"warmstart_verified": ws_res}, indent=2))
        if args.preflight_only and not args.fresh_messages.is_file():
            return

    hist_files: list[Path] = []
    if args.historical_holdout_dir and args.historical_holdout_dir.is_dir():
        for rel in (
            "runpod_panels/dev40_panel.jsonl",
            "stage2_metal/val_m4_20.jsonl",
            "stage2_metal/val_m3_36.jsonl",
            "stage2_metal/val_holdout_cpu_xray_12.jsonl",
        ):
            p = args.historical_holdout_dir / rel
            if p.is_file():
                hist_files.append(p)

    manifest = prepare_stage5_datasets(
        fresh_messages_jsonl=args.fresh_messages,
        holdout12_jsonl=args.holdout12,
        historical_holdouts=hist_files,
        replay_mistral_jsonl=args.replay_mistral_jsonl,
        replay_ds1214_jsonl=args.replay_ds1214_jsonl,
        out_dir=args.out_dir,
        tekken_path=args.tekken_path,
        require_tekken=args.require_tekken,
        require_full_5suite_holdouts=not args.allow_partial_holdouts_for_test,
        require_replay=args.require_replay,
        write_outputs=not args.preflight_only,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
