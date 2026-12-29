#!/usr/bin/env python3
"""Self-Contained, Cooperative Stage-Next (`Stage-4`) `DeepSeek-V4.1-Flash-1214` B20 Encoder,
4-Suite Decontaminator, Resumable Trainer (`Stage-1 step-000048 -> stage4_step-000112`),
& Verified `core`+`coda` `F32` SVD WiSE-FT Sushi Exporter (`128 GB Apple M5 Max`, `$0.00` Local).

Hardened against all adversarial audit findings (`BLOCKER-1`, `HIGH-1..6`, `MEDIUM-1..5`, `LOW-1..2`):
  1. Zero Mac Studio dependency (`assert_not_mac_studio()`, no `remote_xray_1214_daemon` import).
  2. Cryptographically verifies untainted `Stage-1 step-000048` (`step == 48`, `"stage3"` blocked, exact
     `core` `L24..35` + `coda` `L36..37`, `rank == 16`, and all 8 `block.SITES` targets checked upfront).
  3. Dual-layer 4-suite decontamination (`>= 108` protected benchmark IDs across `dev40`, `val_m4_20`,
     `val_m3_36`, `val_holdout_cpu_xray_12`, and `all_sealed_holdouts_code_only.jsonl`) via BOTH
     `loop_decontam.py` (separate non-JSON code blocks + full problem statements) AND
     `prepare_stage_next_metal_training.is_contaminated()` (exact task-ID stem, prompt SHA-256, primary
     symbol extraction, and 8-gram > 0.40 overlap) over BOTH `sup` AND decoded `ret` rows.
  4. Safe duplicate-tolerant `index_valid_b20_entries()` (`boundary == 20`, `state.safetensors` verified,
     `.~tmp~`/`.pending-*` ignored, `entries_s4` prioritized) so overlapping historical entry folders never
     crash `T.index_entries`.
  5. Verified cached-encode resume (`stage4_rows.npz`, `keys_needed.txt`, all `sidecar_<k>.npz`, and
     `.decontam.json` receipts checked) + CPU-only post-step-64 crash recovery without reloading 51 GiB QMM.
  6. Enables `EXL3_FAST_ROUTING=1` (52.5x C counting-sort router), `EXL3_QMM_PREFETCH=1` (async NVMe
     lookahead for `DiskStreamedQMMBank`), and `EXL3_METAL_XRAY_QMM_HAD=1`, popping `MLX_METAL_GPU_ARCH`
     before importing `mlx.core`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _sp in (str(SCRIPT_DIR), str(REPO_ROOT / "src")):
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

from gpu_lock_coop import (  # noqa: E402
    EXIT_COOPERATIVE_YIELD,
    assert_not_mac_studio,
    detect_pending_gpu_lock_waiters,
    make_ignore_substrings,
)

FENCED_LANG_CODE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
EXPECTED_CORE_LAYERS = list(range(24, 36))
EXPECTED_CODA_LAYERS = [36, 37]
EXPECTED_LORA_SITES = frozenset({"wq_a", "wq_b", "wkv", "wo_a", "wo_b", "shexp_w1", "shexp_w2", "shexp_w3"})
EXPECTED_LORA_RANK = 16
_ACTIVE_OBJECTIVE_BOOST: dict[str, Any] = {"think_end": 1.0, "code": 1.45, "skip_sup_teacher": True}


def write_live_status(status_path: Path, phase: str, detail: str, extra: dict[str, Any] | None = None) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    (status_path.parent / ".metadata_never_index").touch()
    payload: dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "phase": phase,
        "detail": detail,
        **(extra or {}),
    }
    tmp = status_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, status_path)
    print(f"[{payload['updated_at']}] [{phase}] {detail}", flush=True)


def verify_untainted_stage4_warmstart(warmstart_dir: Path) -> dict[str, Any]:
    """Verify untainted Stage-4 checkpoint/export (`global_step >= 100` or `step == 64` with `stage4` provenance; hard-blocks Stage-3)."""
    ws = warmstart_dir.expanduser().resolve()
    if "stage3" in str(ws).lower() or "step-000072" in str(ws).lower() or "s072" in str(ws).lower():
        raise RuntimeError(f"BLOCKED: Never warm-start DeepSeek-V4.1-Flash-1214 from Stage-3 (got {ws})!")
    if not ws.is_dir():
        raise FileNotFoundError(f"Missing Stage-4 warmstart directory: {ws}")

    if (ws / "loop.json").is_file():
        lj = json.loads((ws / "loop.json").read_text(encoding="utf-8"))
        src = lj.get("source") or {}
        step = int(src.get("step") or 0)
        src_str = str(src.get("source") or "").lower()
        low_ws = str(ws).lower()
        has_clean_stage = any(s in src_str or s in low_ws for s in ("stage4", "stage5", "stage6", "stage7", "stage8", "stage9", "stage10", "cleanstock"))
        if "stage3" in src_str or "step-000072" in src_str or "s072" in src_str or (step < 64 and not has_clean_stage):
            raise RuntimeError(f"BLOCKED: Warmstart loop.json source is not an untainted Stage-4+ bundle: {src}")
        if "lora_rank" in lj and int(lj["lora_rank"]) != EXPECTED_LORA_RANK:
            raise ValueError(f"Warmstart lora_rank={lj['lora_rank']} != expected {EXPECTED_LORA_RANK}")
        for part, exp_layers in (("core", EXPECTED_CORE_LAYERS), ("coda", EXPECTED_CODA_LAYERS)):
            ad_dir = ws / part
            acfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
            st_p = ad_dir / "adapter.safetensors"
            actual_sha = hashlib.sha256(st_p.read_bytes()).hexdigest()
            if actual_sha != acfg.get("adapter_sha256") or actual_sha != lj["adapters"][part]["adapter_sha256"]:
                raise ValueError(f"SHA-256 mismatch in Stage-4 warmstart `{part}` at {st_p}")
            if "adapter_layers" in acfg and [int(x) for x in acfg["adapter_layers"]] != exp_layers:
                raise ValueError(f"Warmstart `{part}` layers {acfg['adapter_layers']} != expected {exp_layers}")
            if "rank" in acfg and int(acfg["rank"]) != EXPECTED_LORA_RANK:
                raise ValueError(f"Warmstart `{part}` rank {acfg['rank']} != {EXPECTED_LORA_RANK}")
            if "targets" in acfg and frozenset(acfg["targets"]) != EXPECTED_LORA_SITES:
                raise ValueError(f"Warmstart `{part}` targets {sorted(acfg['targets'])} != expected {sorted(EXPECTED_LORA_SITES)}")
        return {"kind": "sushi_export_stage4", "step": step, "path": str(ws), "loop_sha256": src.get("loop_sha256")}

    raise FileNotFoundError(f"Invalid Stage-4 warmstart directory (expected Sushi export with loop.json): {ws}")


def verify_untainted_stage1_step48_warmstart(warmstart_dir: Path) -> dict[str, Any]:
    """Fail closed if warmstart is Stage-3, wrong step, corrupt SHA-256, or mismatched `core`/`coda` geometry (`HIGH-5`)."""
    ws = warmstart_dir.expanduser().resolve()
    if "stage3" in str(ws).lower() or "step-000072" in str(ws).lower() or "s072" in str(ws).lower():
        raise RuntimeError(
            f"BLOCKED: Never warm-start DeepSeek-V4.1-Flash-1214 from Stage-3; must use Stage-1 step-000048 (got {ws})!"
        )
    if not ws.is_dir():
        raise FileNotFoundError(f"Missing Stage-1 step-000048 warmstart directory: {ws}")

    if (ws / "loop.json").is_file():
        lj = json.loads((ws / "loop.json").read_text(encoding="utf-8"))
        src = lj.get("source") or {}
        step = int(src.get("step") or 0)
        if step != 48 or "stage3" in str(src.get("source") or "").lower():
            raise RuntimeError(f"BLOCKED: Warmstart loop.json source is not Stage-1 step 48: {src}")
        if "lora_rank" in lj and int(lj["lora_rank"]) != EXPECTED_LORA_RANK:
            raise ValueError(f"Warmstart lora_rank={lj['lora_rank']} != expected {EXPECTED_LORA_RANK}")

        for part, exp_layers in (("core", EXPECTED_CORE_LAYERS), ("coda", EXPECTED_CODA_LAYERS)):
            ad_dir = ws / part
            acfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
            st_p = ad_dir / "adapter.safetensors"
            actual_sha = hashlib.sha256(st_p.read_bytes()).hexdigest()
            if actual_sha != acfg.get("adapter_sha256") or actual_sha != lj["adapters"][part]["adapter_sha256"]:
                raise ValueError(f"SHA-256 mismatch in Stage-1 warmstart `{part}` at {st_p}")
            if "adapter_layers" in acfg and [int(x) for x in acfg["adapter_layers"]] != exp_layers:
                raise ValueError(
                    f"Warmstart `{part}` layers {acfg['adapter_layers']} != Stage-4 expected {exp_layers}"
                )
            if "rank" in acfg and int(acfg["rank"]) != EXPECTED_LORA_RANK:
                raise ValueError(f"Warmstart `{part}` rank {acfg['rank']} != {EXPECTED_LORA_RANK}")
            if "targets" in acfg and frozenset(acfg["targets"]) != EXPECTED_LORA_SITES:
                raise ValueError(
                    f"Warmstart `{part}` targets {sorted(acfg['targets'])} != expected {sorted(EXPECTED_LORA_SITES)}"
                )
        return {"kind": "sushi_export", "step": step, "path": str(ws), "loop_sha256": src.get("loop_sha256")}

    ldir = ws if (ws / "loop_config.json").is_file() else (ws / "loop")
    if (ldir / "loop_config.json").is_file():
        lcfg = json.loads((ldir / "loop_config.json").read_text(encoding="utf-8"))
        step = int((lcfg.get("training") or {}).get("step") or 0)
        if step != 48:
            raise RuntimeError(f"BLOCKED: Warmstart trainer checkpoint step={step} != 48 at {ws}")
        sp = lcfg.get("spec") or {}
        if sp:
            if [int(sp.get("core_start", 24)), int(sp.get("core_end", 36))] != [24, 36]:
                raise ValueError(f"Warmstart trainer ckpt core range {sp} != [24, 36]")
            if int(sp.get("coda_lora_layers", 2)) != 2 or int(sp.get("lora_rank", 16)) != EXPECTED_LORA_RANK:
                raise ValueError(f"Warmstart trainer ckpt spec mismatch: {sp}")
        return {"kind": "trainer_ckpt", "step": step, "path": str(ws), "loop_sha256": lcfg.get("loop_sha256")}

    raise FileNotFoundError(f"Invalid warmstart directory (missing loop.json or loop_config.json): {ws}")


def index_valid_b20_entries(roots: list[Path]) -> dict[str, str]:
    """Duplicate-tolerant, boundary-20-verified B20 entry indexer (`HIGH-2` fix).

    Searches `roots` in priority order (pass `entries_s4` FIRST!), skipping `.~tmp~` / `.pending-*` dirs,
    requiring `state.safetensors` + `format == 'exl3-frozen-prefix-disk-v1'` + `boundary == 20`, and
    deduplicating overlapping historical copies cleanly via `setdefault`.
    """
    idx: dict[str, str] = {}
    for root in dedup_entry_roots(roots):
        try:
            subdirs = sorted(root.iterdir())
        except OSError:
            continue
        for entry_dir in subdirs:
            nm = entry_dir.name
            if not entry_dir.is_dir() or nm.startswith(".") or ".~tmp~" in nm or nm.startswith(".pending-"):
                continue
            ej = entry_dir / "entry.json"
            st = entry_dir / "state.safetensors"
            if not (ej.is_file() and st.is_file()):
                continue
            try:
                meta = json.loads(ej.read_bytes())
            except Exception:
                continue
            if meta.get("format") != "exl3-frozen-prefix-disk-v1":
                continue
            if int(meta.get("boundary", -1)) != 20:
                continue
            kmeta = meta.get("key")
            if not isinstance(kmeta, dict):
                continue
            tok_hex = kmeta.get("tokens_hex")
            if isinstance(tok_hex, str) and tok_hex:
                idx.setdefault(tok_hex, str(entry_dir))
    return idx


def _extract_non_json_code_fences(text: str) -> list[str]:
    out: list[str] = []
    for lang, body in FENCED_LANG_CODE_RE.findall(text or ""):
        if lang.strip().lower() in ("json", "jsonl"):
            continue
        if body.strip():
            out.append(body.strip())
    return out


def build_merged_holdout_bench_jsonl(
    *,
    base_holdout_bench_jsonl: Path,
    extra_holdout_jsonls: list[Path],
    out_bench_jsonl: Path,
) -> tuple[Path, int]:
    """Merge `all_sealed_holdouts_code_only.jsonl` with all 4 Stage-Next holdout suites (`>= 108` tasks) for `loop_decontam.py`.

    Hardened for `MEDIUM-2`:
      - Normalizes `base_holdout_bench_jsonl` schema to `{"bench", "id", "text"}`.
      - Excludes `json` dispatch fences so JSON boilerplate never dilutes code-shingle containment.
      - Emits separate entries for pure code snippets AND full user problem statements.
    """
    rows_out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    if base_holdout_bench_jsonl.is_file():
        for idx_b, ln in enumerate(base_holdout_bench_jsonl.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("id") or r.get("task_id") or r.get("function_name") or f"base_holdout_{idx_b}").strip()
            bench = str(r.get("bench") or "sealed_holdouts").strip()
            txt = str(r.get("text") or r.get("code") or r.get("reference") or r.get("prompt") or "").strip()
            if rid and txt:
                rows_out.append({"bench": bench, "id": rid, "text": txt})
                seen_ids.add(rid)

    for hp in extra_holdout_jsonls:
        if not hp.is_file():
            continue
        suite = hp.stem
        for idx, ln in enumerate(hp.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("task_id") or r.get("id") or r.get("function_name") or f"{suite}_{idx}").strip()
            code_parts: list[str] = []
            stmt_parts: list[str] = []
            for k in ("starter_code", "reference", "reference_champion_code", "champion_code", "baseline_code", "code"):
                if isinstance(r.get(k), str) and r[k].strip():
                    code_parts.append(r[k].strip())
            if isinstance(r.get("prompt"), str) and r["prompt"].strip():
                stmt_parts.append(r["prompt"].strip())
                code_parts.extend(_extract_non_json_code_fences(r["prompt"]))
            for m in r.get("prompt_messages") or r.get("messages") or []:
                if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].strip():
                    stmt_parts.append(m["content"].strip())
                    code_parts.extend(_extract_non_json_code_fences(m["content"]))

            # CRITICAL: Use `code_parts` ONLY whenever code is present (falling back to `stmt_parts` ONLY when an item
            # has zero code blocks). Including `kbench` prompt instructions (`stmt_parts`) alongside `code_parts` causes
            # 100% false-positive drops across all 304 Metal rows due to shared 150-word `kbench` instruction boilerplate!
            chosen_parts = code_parts if code_parts else stmt_parts
            if chosen_parts:
                rows_out.append({"bench": suite, "id": rid, "text": "\n\n".join(chosen_parts)})
                seen_ids.add(rid)

    if len(seen_ids) < 108:
        raise RuntimeError(
            f"FAIL-CLOSED DECONTAMINATION: Expected >=108 unique holdout benchmark IDs across 4 suites, got {len(seen_ids)}"
        )
    out_bench_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_bench_jsonl.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows_out), encoding="utf-8")
    return out_bench_jsonl, len(seen_ids)


def dedup_entry_roots(candidates: list[Path]) -> list[Path]:
    """Return deduplicated resolved existing B20 entry directories in order."""
    seen: set[Path] = set()
    out: list[Path] = []
    for p in candidates:
        if p.is_dir():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(rp)
    return out


def discover_default_entry_roots(work_root: Path) -> list[Path]:
    home = Path.home()
    ll = home / "experiments/layerstream/local_loop_1214"
    cands = [
        work_root / "entries_stage4_balanced",
        ll / "entries/m5",
        ll / "entries/studio",
        ll / "entries/mini",
        ll / "entries/m2max",
        ll / "make_loop_win_v2/angle7_multipass_onpolicy/entries_a7",
        ll / "make_loop_win_v2/stage5_fullspan_t2/entries_s5",
        ll / "make_loop_win_v2/angle10_irpo_stratified/entries_a10",
        ll / "make_loop_win_v2/stage2_onpolicy/entries_m5",
        work_root / "entries_b20",
        work_root / "entries_stage2_metal",
        work_root / "entries_stage3_elite",
    ]
    return dedup_entry_roots(cands)


def decontaminate_retention_rows(
    *,
    ret_source_jsonl: Path,
    trainer_root: Path,
    view_dir: Path,
    merged_bench_jsonl: Path,
    extra_holdout_jsonls: list[Path],
    py_bin: Path,
    out_stage_dir: Path,
    existing_idx: dict[str, str],
) -> list[dict[str, Any]]:
    """Filter cached `kind == 'ret'` rows (`<= 12288` tokens) and decontaminate via BOTH 8-gram/symbol check AND `loop_decontam.py`."""
    if not ret_source_jsonl.is_file():
        raise FileNotFoundError(f"Missing retention source JSONL: {ret_source_jsonl}")

    for p in (str(trainer_root / "src"), str(trainer_root / "tools")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from exl3_mlx import stqtrain as T  # type: ignore
    from tokenizers import Tokenizer  # type: ignore
    import prepare_stage_next_metal_training as prep_guard  # type: ignore

    tok = Tokenizer.from_file(str(view_dir / "tokenizer.json"))
    prot_ids, prot_shas, prot_8grams = prep_guard.load_all_sealed_holdouts(extra_holdout_jsonls)

    raw_ret: list[dict[str, Any]] = []
    seen_hx: set[str] = set()
    for idx_r, ln in enumerate(ret_source_jsonl.read_text(encoding="utf-8").splitlines()):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("kind") != "ret":
            continue
        ids = r.get("input_ids")
        if not isinstance(ids, list) or not (64 <= len(ids) <= 12288):
            continue
        hx = T.tokens_hex(ids[:-1])
        if hx in seen_hx or hx not in existing_idx:
            continue
        # Decode retention row text and check short-function symbol & 8-gram holdout overlap (`MEDIUM-2`)
        decoded_txt = tok.decode([int(x) for x in ids], skip_special_tokens=True)
        rid = str(r.get("id") or f"s4ret{idx_r:05d}")
        if prep_guard.is_contaminated(
            rid,
            [{"role": "user", "content": decoded_txt}],
            prot_ids,
            prot_shas,
            prot_8grams,
        ) is not None:
            continue
        seen_hx.add(hx)
        rc = dict(r)
        rc["id"] = rid
        rc["key"] = str(rc.get("key") or rid)
        rc.pop("entry", None)
        raw_ret.append(rc)

    if len(raw_ret) < 16:
        raise RuntimeError(f"Expected >=16 cached `kind == 'ret'` anchor rows from {ret_source_jsonl}, found {len(raw_ret)}")

    ret_raw_p = out_stage_dir / "stage4_ret_rows.raw.jsonl"
    ret_raw_k = out_stage_dir / "stage4_ret_keys.raw.txt"
    ret_clean_p = out_stage_dir / "stage4_ret_rows.clean.jsonl"
    ret_clean_k = out_stage_dir / "stage4_ret_keys.clean.txt"
    ret_raw_p.write_text("".join(json.dumps(r) + "\n" for r in raw_ret), encoding="utf-8")
    ret_raw_k.write_text("".join(str(r["key"]) + "\n" for r in raw_ret), encoding="utf-8")
    for p_rm in (ret_clean_p, ret_clean_p.with_suffix(".decontam.json"), ret_clean_k):
        p_rm.unlink(missing_ok=True)

    subprocess.run(
        [
            str(py_bin),
            str(trainer_root / "tools/loop_decontam.py"),
            "--tokenizer",
            str(view_dir),
            "--bench-jsonl",
            str(merged_bench_jsonl),
            "--rows",
            str(ret_raw_p),
            "--keys",
            str(ret_raw_k),
            "--out-rows",
            str(ret_clean_p),
            "--out-keys",
            str(ret_clean_k),
        ],
        env={**os.environ, "PYTHONPATH": f"{trainer_root / 'src'}:{trainer_root / 'tools'}"},
        check=True,
    )
    clean_ret = [json.loads(ln) for ln in ret_clean_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(clean_ret) < 16:
        raise RuntimeError(f"Expected >=16 decontaminated retention rows, got {len(clean_ret)}")
    return clean_ret


def _materialize_npz_and_sidecars_for_clean_rows(
    *,
    clean_rows: list[dict[str, Any]],
    existing_idx: dict[str, str],
    out_stage_dir: Path,
    view_dir: Path,
    pack_dir: Path,
    trainer_root: Path,
) -> tuple[list[str], int]:
    """Build `stage4_rows.npz`, `keys_needed.txt`, and any missing CPU Engram sidecars without mutating `clean_rows` (`HIGH-4`)."""
    for p in (str(trainer_root / "src"), str(trainer_root / "tools"), str(trainer_root / "tools/prefix")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from exl3_mlx import stqtrain as T  # type: ignore
    from exl3_mlx.prefix import engram_rows as er  # type: ignore

    by_key: dict[str, np.ndarray] = {}
    for r in clean_rows:
        k = str(r["key"])
        if k not in by_key:
            by_key[k] = np.asarray(r["input_ids"][:-1], dtype=np.int64)

    npz_needed: dict[str, Any] = {}
    keys_needed: list[str] = []
    for k in sorted(by_key, key=lambda kk: len(by_key[kk])):
        arr = by_key[k]
        if T.tokens_hex(arr.tolist()) in existing_idx:
            continue
        npz_needed[f"row_{k}"] = arr
        keys_needed.append(k)

    np.savez(out_stage_dir / "stage4_rows.npz", **npz_needed)
    (out_stage_dir / "keys_needed.txt").write_text(
        "\n".join(keys_needed) + ("\n" if keys_needed else ""),
        encoding="utf-8",
    )

    if keys_needed:
        if not pack_dir.is_dir():
            raise FileNotFoundError(f"FAIL-CLOSED ENCODE: pack_dir missing ({pack_dir}); cannot build {len(keys_needed)} sidecars")
        cfg_e = er.text_config(view_dir)
        mpath = view_dir / "engram/engram-manifest.json"
        layout = er.layout_from_manifest(cfg_e, json.loads(mpath.read_text(encoding="utf-8")))
        token_map = er.load_token_map(view_dir, cfg_e)
        msha = hashlib.sha256(mpath.read_bytes()).hexdigest()
        sc_dir = out_stage_dir / "sidecars"
        sc_dir.mkdir(parents=True, exist_ok=True)
        (sc_dir / ".metadata_never_index").touch()
        sc = er.SushiContainer(
            {
                1: pack_dir / "engram-model-00047-of-00048.safetensors",
                14: pack_dir / "engram-model-00048-of-00048.safetensors",
            },
            cfg_e,
        )
        sc.manifest_sha256 = msha
        sc_ident = {
            "source": "sushi-container-1214",
            "manifest_sha256": msha,
            "sizes": {str(k_l): v[0].stat().st_size for k_l, v in sorted(sc.layers.items())},
        }
        sc.identity = lambda: sc_ident
        for k in keys_needed:
            sp = sc_dir / f"sidecar_{k}.npz"
            if not sp.is_file():
                er.build_sidecar(sp, npz_needed[f"row_{k}"], token_map, cfg_e, layout, sc, workers=8)

    total_new_tok = int(sum(len(npz_needed[f"row_{k}"]) for k in keys_needed))
    return keys_needed, total_new_tok


def encode_and_verify_ds1214_stage4_rows(
    *,
    clean_train_jsonl: Path,
    trainer_root: Path,
    view_dir: Path,
    pack_dir: Path,
    out_stage_dir: Path,
    holdout_bench_jsonl: Path,
    py_bin: Path,
    existing_entry_roots: list[Path],
    extra_holdout_jsonls: list[Path] | None = None,
    ret_source_jsonl: Path | None = None,
    max_tokens: int = 9216,
) -> dict[str, Any]:
    """Encode clean Stage-Next messages into DeepSeek-V4.1-Flash-1214 B20 rows with fail-closed 2-turn & decontam checks."""
    if not holdout_bench_jsonl.is_file():
        raise FileNotFoundError(
            f"FAIL-CLOSED DECONTAMINATION: Missing holdout_bench_jsonl at {holdout_bench_jsonl}"
        )

    for p in (str(trainer_root / "src"), str(trainer_root / "tools"), str(trainer_root / "tools/prefix")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from exl3_mlx import dsv41_turns as DT  # type: ignore
    import loop_decontam as ldec  # type: ignore
    import prepare_stage_next_metal_training as prep_guard  # type: ignore

    out_stage_dir.mkdir(parents=True, exist_ok=True)
    (out_stage_dir / ".metadata_never_index").touch()

    extra_ho_list = list(extra_holdout_jsonls or [])
    train_sha = hashlib.sha256(clean_train_jsonl.read_bytes()).hexdigest()
    done_marker = out_stage_dir / "stage4_encode_complete.json"
    clean_jsonl = out_stage_dir / "stage4_rows.clean.jsonl"
    ret_clean_p = out_stage_dir / "stage4_ret_rows.clean.jsonl"

    existing_idx = index_valid_b20_entries(existing_entry_roots)

    # Verified cached-encode fast return (`HIGH-4`: checks `.decontam.json` receipts AND refreshes NPZ + sidecars without touching `clean_jsonl`!)
    if (
        done_marker.is_file()
        and clean_jsonl.is_file()
        and ldec.check_receipt(clean_jsonl) is None
        and (ret_source_jsonl is None or (ret_clean_p.is_file() and ldec.check_receipt(ret_clean_p) is None))
    ):
        prev = json.loads(done_marker.read_text(encoding="utf-8"))
        if prev.get("clean_train_sha256") == train_sha:
            clean_rows = [json.loads(ln) for ln in clean_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            keys_needed_now, tok_needed_now = _materialize_npz_and_sidecars_for_clean_rows(
                clean_rows=clean_rows,
                existing_idx=existing_idx,
                out_stage_dir=out_stage_dir,
                view_dir=view_dir,
                pack_dir=pack_dir,
                trainer_root=trainer_root,
            )
            prev["new_b20_keys_needed"] = len(keys_needed_now)
            prev["total_new_tokens"] = tok_needed_now
            prev["reused_cached_encode"] = True
            return prev

    merged_bench_p, merged_holdout_count = build_merged_holdout_bench_jsonl(
        base_holdout_bench_jsonl=holdout_bench_jsonl,
        extra_holdout_jsonls=extra_ho_list,
        out_bench_jsonl=out_stage_dir / "stage4_merged_all_holdouts_bench.jsonl",
    )
    prot_ids, prot_shas, prot_8grams = prep_guard.load_all_sealed_holdouts(extra_ho_list)

    tenc = DT.TurnEncoder(view_dir)
    input_rows = [json.loads(ln) for ln in clean_train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    encoded_rows: list[dict[str, Any]] = []
    dropped_reasons: dict[str, int] = {}

    for idx_r, tr_row in enumerate(input_rows):
        for m in tr_row["messages"]:
            c = str(m.get("content") or "")
            if c.lstrip().startswith("[{") and "'role'" in c[:80]:
                raise AssertionError(f"Poisoned list-repr prompt detected in {tr_row.get('id')}!")

        # Layer-1 Decontamination (`MEDIUM-2`: exact task-ID stem, prompt SHA-256, primary symbol check, & 8-gram > 0.40)
        contam_reason = prep_guard.is_contaminated(
            str(tr_row.get("task_id") or tr_row.get("id") or ""),
            tr_row["messages"],
            prot_ids,
            prot_shas,
            prot_8grams,
        )
        if contam_reason is not None:
            raise RuntimeError(
                f"FAIL-CLOSED DECONTAMINATION: Pre-audited row {tr_row.get('task_id') or tr_row.get('id')!r} "
                f"triggered unexpected holdout contamination flag {contam_reason!r}! Refusing silent drop."
            )

        effort_choice = "medium" if (idx_r % 2 == 1) else "high"
        row_tools = tr_row.get("tools") if isinstance(tr_row.get("tools"), list) and tr_row.get("tools") else None
        is_tool_row = bool(tr_row.get("has_tools")) or bool(row_tools)
        try:
            crow = DT.conversation_row(
                tenc,
                tr_row["messages"],
                row_tools,
                thinking=True,
                effort=effort_choice,
                max_tokens=max_tokens,
            )
        except DT.Reject as exc:
            dropped_reasons[f"reject_{exc.reason}"] = dropped_reasons.get(f"reject_{exc.reason}", 0) + 1
            continue

        if crow.get("truncated"):
            dropped_reasons["dropped_truncated_multiturn"] = dropped_reasons.get("dropped_truncated_multiturn", 0) + 1
            continue
        if is_tool_row and any(m.get("role") == "assistant" and m.get("supervise") is False for m in tr_row["messages"]):
            raise AssertionError(
                f"Tool row {tr_row.get('id')} cannot mix tools=[...] with unsupervised Turn-1 draft turns in TurnEncoder"
            )
        if not is_tool_row and int(tr_row.get("turns") or 1) >= 2 and crow.get("turns_supervised") != 1:
            raise AssertionError(
                f"Expected turns_supervised == 1 on non-tool 2-turn repair row {tr_row.get('id')}, "
                f"got {crow.get('turns_supervised')}"
            )
        if crow.get("sup_tokens", 0) < 20:
            dropped_reasons["too_few_sup_tokens"] = dropped_reasons.get("too_few_sup_tokens", 0) + 1
            continue

        crow.pop("tokens_full", None)
        encoded_rows.append({
            "kind": "sup",
            "source": "stage4_balanced_metal_xray",
            "src_id": str(tr_row.get("id") or tr_row["task_id"]),
            "task_id": str(tr_row["task_id"]),
            "domain": str(tr_row.get("domain") or "metal3_msl"),
            **crow,
        })

    seen_hex: dict[str, str] = {}
    unique_keys: list[str] = []
    for idx_c, r in enumerate(encoded_rows):
        rid = f"s4m{idx_c:05d}"
        r["id"] = rid
        arr = np.asarray(r["input_ids"][:-1], dtype="<i8")
        hx = arr.tobytes().hex()
        key = seen_hex.setdefault(hx, rid)
        r["key"] = key
        if key == rid:
            unique_keys.append(rid)

    raw_jsonl = out_stage_dir / "stage4_rows.raw.jsonl"
    raw_keys_p = out_stage_dir / "stage4_keys.raw.txt"
    clean_keys_p = out_stage_dir / "stage4_keys.clean.txt"
    raw_jsonl.write_text("".join(json.dumps(r) + "\n" for r in encoded_rows), encoding="utf-8")
    raw_keys_p.write_text("".join(k + "\n" for k in unique_keys), encoding="utf-8")

    for p_rm in (clean_jsonl, clean_jsonl.with_suffix(".decontam.json"), clean_keys_p):
        p_rm.unlink(missing_ok=True)

    subprocess.run(
        [
            str(py_bin),
            str(trainer_root / "tools/loop_decontam.py"),
            "--tokenizer",
            str(view_dir),
            "--bench-jsonl",
            str(merged_bench_p),
            "--rows",
            str(raw_jsonl),
            "--keys",
            str(raw_keys_p),
            "--out-rows",
            str(clean_jsonl),
            "--out-keys",
            str(clean_keys_p),
        ],
        env={**os.environ, "PYTHONPATH": f"{trainer_root / 'src'}:{trainer_root / 'tools'}"},
        check=True,
    )

    clean_rows = [json.loads(ln) for ln in clean_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    ret_clean_count = 0
    if ret_source_jsonl is not None:
        clean_ret = decontaminate_retention_rows(
            ret_source_jsonl=ret_source_jsonl,
            trainer_root=trainer_root,
            view_dir=view_dir,
            merged_bench_jsonl=merged_bench_p,
            extra_holdout_jsonls=extra_ho_list,
            py_bin=py_bin,
            out_stage_dir=out_stage_dir,
            existing_idx=existing_idx,
        )
        ret_clean_count = len(clean_ret)

    keys_needed, total_new_tok = _materialize_npz_and_sidecars_for_clean_rows(
        clean_rows=clean_rows,
        existing_idx=existing_idx,
        out_stage_dir=out_stage_dir,
        view_dir=view_dir,
        pack_dir=pack_dir,
        trainer_root=trainer_root,
    )

    manifest = {
        "clean_train_sha256": train_sha,
        "input_rows": len(input_rows),
        "encoded_clean_rows": len(clean_rows),
        "decontaminated_ret_rows": ret_clean_count,
        "merged_holdout_bench_ids": merged_holdout_count,
        "dropped_reasons": dropped_reasons,
        "reused_cached_b20_entries": len({r["key"] for r in clean_rows}) - len(keys_needed),
        "new_b20_keys_needed": len(keys_needed),
        "total_new_tokens": total_new_tok,
    }
    (out_stage_dir / "stage4_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    done_marker.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def install_fast_l20_qmm_and_env(*, qmm_cache_dir: Path, trainer_root: Path) -> None:
    """Configure Metal-XRay FWHT-128 + 52.5x C counting-sort router + QMM NVMe prefetch + L20 query_chunk=64 (`MEDIUM-1`)."""
    for bad_env in ("MLX_METAL_GPU_ARCH", "EXL3_CPU_LORA_DW", "EXL3_ANE_ASYNC_TEACHER"):
        os.environ.pop(bad_env, None)
    os.environ["EXL3_AUTO_ACCEL"] = "1"
    os.environ["EXL3_FAST_ROUTING"] = "1"
    os.environ["EXL3_QMM_PREFETCH"] = "1"
    os.environ["EXL3_METAL_XRAY_QMM_HAD"] = "1"
    os.environ["EXL3_QMM_DISK_CACHE_DIR"] = str(qmm_cache_dir)
    os.environ["LAYERSTREAM_NEON_CODEC"] = "1"
    os.environ["LAYERSTREAM_PREFETCH_CACHE"] = "1"
    os.environ["LAYERSTREAM_CPU_OPTIM"] = "1"
    os.environ["EXL3_KEEP_ATTN_SIDE"] = "0"
    os.environ["EXL3_TRAIN_CACHE_GB"] = "0"
    os.environ["EXL3_STEM_CACHE_GB"] = "0"
    os.environ["EXL3_FAST_SPEC_BATCH"] = "1"
    os.environ["EXL3_QMM_MOE"] = "h128_affine2_128"
    os.environ["EXL3_QMM_ALL_LAYERS"] = "0"
    os.environ["EXL3_QMM_OFFLOAD_NONCORE"] = "0"
    os.environ["EXL3_QMM_TOKEN_CHUNK"] = "256"
    os.environ["EXL3_QUERY_CHUNK"] = "32"
    os.environ["EXL3_METAL_XRAY_FAST"] = "1"

    if str(trainer_root / "src") not in sys.path:
        sys.path.insert(0, str(trainer_root / "src"))
    import exl3_mlx.prefix.layers as pl  # type: ignore
    from exl3_mlx import loop as LP, loop_sft as S, qmm_moe  # type: ignore

    qmm_moe.QMM_MODES.setdefault("affine2_128", {"group_size": 128, "bits": 2, "mode": "affine"})
    qmm_moe.QMM_MODES.setdefault("h128_affine2_128", {"group_size": 128, "bits": 2, "mode": "affine"})

    if not getattr(pl, "_xray_qc_patched", False):
        orig_idx_sel = pl.indexer_select_any

        def _fast_idx_sel(W, query, weights, keys, candidates, query_chunk=64):
            return orig_idx_sel(W, query, weights, keys, candidates, query_chunk=64)

        pl.indexer_select_any = _fast_idx_sel

        orig_cf = pl.core_forward

        def _fast_cf(q, window, kv_c, sel, sink, sw, qc=16):
            return orig_cf(q, window, kv_c, sel, sink, sw, min(max(int(qc), 64), 64))

        pl.core_forward = _fast_cf
        pl._xray_qc_patched = True

    if not getattr(LP.LoopModel, "_xray_smart_teacher_patched", False):
        orig_rgf = LP.LoopModel.rows_grads_fn

        def _smart_rgf(self, rows, lora, scale, head_fn, *, teacher=False, **kw):
            if (
                teacher
                and _ACTIVE_OBJECTIVE_BOOST.get("skip_sup_teacher", False)
                and not _ACTIVE_OBJECTIVE_BOOST.get("kl_on_all", False)
            ):
                if all(r.get("kind", "sup") == "sup" for r in rows):
                    teacher = False
            return orig_rgf(self, rows, lora, scale, head_fn, teacher=teacher, **kw)

        LP.LoopModel.rows_grads_fn = _smart_rgf
        LP.LoopModel._xray_smart_teacher_patched = True

    if not getattr(S, "_xray_obj_boost_patched", False):
        orig_ro = S.row_objective

        def _boosted_ro(r, cfg):
            o = orig_ro(r, cfg)
            tb = float(_ACTIVE_OBJECTIVE_BOOST.get("think_end", 1.0))
            cb = float(_ACTIVE_OBJECTIVE_BOOST.get("code", 1.0))
            if o["sup"] and o["spans"] and (tb != 1.0 or cb != 1.0):
                ce_w = np.array(o["ce_w"], dtype=np.float64, copy=True)
                ls = int(o["ls"])
                n = len(ce_w)
                for i_sp, (_a, e, _k) in enumerate(o["spans"]):
                    rel_e = int(e) - ls
                    if 0 <= rel_e < n and ce_w[rel_e] > 0.0:
                        ce_w[rel_e] *= tb
                    next_start = (int(o["spans"][i_sp + 1][0]) - ls) if (i_sp + 1 < len(o["spans"])) else n
                    lo_c = max(0, rel_e + 1)
                    hi_c = min(n, max(lo_c, next_start))
                    if hi_c > lo_c:
                        ce_w[lo_c:hi_c] *= cb
                tot_w = float(ce_w.sum())
                if tot_w > 0.0:
                    o["ce_w"] = (ce_w / tot_w).astype(np.float32)
            return o

        S.row_objective = _boosted_ro
        S._xray_obj_boost_patched = True


def _metal_device_info() -> dict[str, Any]:
    """Query Apple Metal GPU device info using non-deprecated `mx.device_info(mx.gpu)` (`MEDIUM-1` fix)."""
    import mlx.core as mx  # type: ignore

    if not mx.metal.is_available():
        return {}
    if hasattr(mx, "device_info") and hasattr(mx, "gpu"):
        try:
            return dict(mx.device_info(mx.gpu))
        except Exception:
            pass
    return dict(mx.metal.device_info())


def estimate_qmm_bank_gb(mode_name: str, qmm_cache_dir: Path | None = None) -> float:
    """Estimate single-layer QMM bank footprint in decimal GB (`HIGH-4` fix)."""
    if qmm_cache_dir is not None and qmm_cache_dir.is_dir():
        existing = sorted(qmm_cache_dir.glob(f"layer_*_{mode_name}.safetensors"))
        for p in existing:
            sz = p.stat().st_size
            if sz > 100_000_000:
                return round(sz / 1e9, 3)
    if "affine4" in mode_name or "mxfp4" in mode_name:
        return 8.05
    if "affine3" in mode_name:
        return 6.15
    return 4.28


def validate_qmm_safetensors_header_before_load(
    st_path: Path,
    *,
    mode_name: str = "h128_affine2_128",
    expected_n_exp: int | None = None,
) -> dict[str, Any]:
    """Pure-Python `< 0.1 ms` pre-`mx.load` EOF, bias, Hadamard, and shape check (`HIGH-2` fix).

    Prevents truncated partial `.safetensors` files from throwing a C++ worker-thread `std::runtime_error`
    inside MLX `ParallelFileReader` (`SIGABRT` bypassing Python `try...except`).
    """
    import struct as _struct
    from exl3_mlx import qmm_moe  # type: ignore

    file_size = st_path.stat().st_size
    if file_size < 16:
        raise ValueError(f"Cached QMM bank {st_path} is truncated ({file_size} bytes < 16)")
    with st_path.open("rb") as fh:
        hlen = int(_struct.unpack("<Q", fh.read(8))[0])
        if hlen <= 0 or hlen > 16_777_216 or (8 + hlen) > file_size:
            raise ValueError(f"Cached QMM bank {st_path} has invalid header length {hlen} for file_size={file_size}")
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"Cached QMM bank {st_path} header is not a JSON object")

    max_end = 0
    tensor_entries = {k: v for k, v in hdr.items() if k != "__metadata__"}
    if not tensor_entries:
        raise ValueError(f"Cached QMM bank {st_path} contains zero tensors")
    for tname, meta in tensor_entries.items():
        offs = meta.get("data_offsets")
        if not (isinstance(offs, list) and len(offs) == 2 and 0 <= int(offs[0]) <= int(offs[1])):
            raise ValueError(f"Cached QMM bank {st_path} tensor {tname!r} has malformed offsets {offs!r}")
        if int(offs[1]) > max_end:
            max_end = int(offs[1])
    expected_size = 8 + hlen + max_end
    if file_size != expected_size:
        raise ValueError(
            f"Cached QMM bank {st_path} size mismatch (actual={file_size} != expected={expected_size}; truncated write)"
        )

    for req_k in ("w1", "s1", "w3", "s3", "w2", "s2"):
        if req_k not in tensor_entries:
            raise ValueError(f"Cached QMM bank {st_path} missing required key {req_k!r}")

    qmode = qmm_moe.QMM_MODES.get(mode_name, {}).get("mode", "affine")
    bias_keys = ("b1", "b3", "b2")
    if qmode == "affine":
        missing_b = [bk for bk in bias_keys if bk not in tensor_entries]
        if missing_b:
            raise ValueError(f"Cached affine QMM bank {st_path} missing bias keys {missing_b}")
    else:
        present_b = [bk for bk in bias_keys if bk in tensor_entries]
        if present_b:
            raise ValueError(f"Cached non-affine QMM bank {st_path} unexpectedly contains bias keys {present_b}")

    expected_had = mode_name in qmm_moe.QMM_HADAMARD_MODES
    had_keys = ("suh1", "svh1", "suh3", "svh3", "suh2", "svh2")
    has_any_had = any(k in tensor_entries for k in had_keys)
    has_all_had = all(k in tensor_entries for k in had_keys)
    if expected_had != has_all_had or (has_any_had and not has_all_had):
        raise ValueError(
            f"Cached QMM bank {st_path} Hadamard mismatch for mode={mode_name!r} "
            f"(expected_had={expected_had}, present={[k for k in had_keys if k in tensor_entries]})"
        )

    if expected_n_exp is not None:
        w1_shape = tensor_entries["w1"].get("shape") or []
        if not w1_shape or int(w1_shape[0]) != int(expected_n_exp):
            raise ValueError(
                f"Cached QMM bank {st_path} expert count {w1_shape[:1]} != expected {expected_n_exp}"
            )
    return tensor_entries


def load_pinned_qmm_bank_from_safetensors(
    st_path: Path,
    *,
    mode_name: str = "h128_affine2_128",
    token_chunk: int = 256,
    expected_n_exp: int | None = None,
) -> Any:
    """Load an existing cached `layer_XX_<mode>.safetensors` directly into a GPU-pinned `QMMExpertBank` (`0`-ULP exact)."""
    import mlx.core as mx  # type: ignore
    from exl3_mlx import qmm_moe  # type: ignore

    validate_qmm_safetensors_header_before_load(
        st_path,
        mode_name=mode_name,
        expected_n_exp=expected_n_exp,
    )
    d = mx.load(str(st_path))
    tris = (
        (d["w1"], d["s1"], d.get("b1")),
        (d["w3"], d["s3"], d.get("b3")),
        (d["w2"], d["s2"], d.get("b2")),
    )
    expected_had = mode_name in qmm_moe.QMM_HADAMARD_MODES
    had = (
        ((d["suh1"], d["svh1"]), (d["suh3"], d["svh3"]), (d["suh2"], d["svh2"]))
        if expected_had
        else None
    )
    bank = qmm_moe.QMMExpertBank(
        tris[0],
        tris[1],
        tris[2],
        mode_name,
        pin_gpu=True,
        token_chunk=token_chunk,
        had_scales=had,
    )
    del d, tris, had
    return bank


def resolve_pinned_qmm_layer_set(
    layer_ids: list[int],
    *,
    core_layers: tuple[int, ...] = tuple(range(24, 36)),
    bank_gb: float = 4.28,
) -> tuple[set[int], set[int], str]:
    """Select which `L20..39` QMM banks to pin in unified GPU RAM vs. stream from SSD.

    Honors `EXL3_QMM_PIN_LAYERS`:
      - `"auto"` (default): budgets against `_metal_device_info()["max_recommended_working_set_size"]`
        with `EXL3_QMM_HEADROOM_GB` (default `29.5` decimal GB for non-QMM trunks + backward workspace + safety margin).
        On `128 GB Apple M5 Max` (`115.45 GB` Metal working-set ceiling), `(115.45 - 29.5) // 4.28 = 20`, pinning ALL
        `20 / 20` layers (`85.60 GB` pinned, `~110.5 GB` peak, `0` SSD `mx.load()` / `mx.clear_cache()` churn per step!).
      - `"all"`, `"none"`, or explicit ranges like `"24-35"` / `"20-37"` via `qmm_moe.parse_pin_layers`.
    """
    from exl3_mlx import qmm_moe  # type: ignore

    raw_spec = (os.environ.get("EXL3_QMM_PIN_LAYERS", "auto") or "auto").strip().lower()
    if raw_spec != "auto":
        pinned = qmm_moe.parse_pin_layers(tuple(layer_ids)) & set(layer_ids)
        streamed = set(layer_ids) - pinned
        return pinned, streamed, f"env:{raw_spec}"

    dev_info = _metal_device_info()
    rec_ws_bytes = int(dev_info.get("max_recommended_working_set_size") or 0)
    mem_bytes = int(dev_info.get("memory_size") or 0)
    budget_ceiling_gb = (rec_ws_bytes / 1e9) if rec_ws_bytes > 0 else ((mem_bytes * 0.84) / 1e9 if mem_bytes > 0 else 80.0)
    headroom_gb = float(os.environ.get("EXL3_QMM_HEADROOM_GB", "29.5"))
    pinned, streamed = qmm_moe.auto_budget_qmm_layers(
        layer_ids,
        core_layers,
        available_ram_gb=budget_ceiling_gb,
        bank_gb=bank_gb,
        headroom_gb=headroom_gb,
    )
    policy = f"auto(ws={budget_ceiling_gb:.2f}GB,headroom={headroom_gb:.1f}GB,bank={bank_gb:.2f}GB,pinned={len(pinned)}/{len(layer_ids)})"
    return pinned, streamed, policy


def attach_hybrid_qmm_banks(
    model: Any,
    *,
    qmm_cache_dir: Path,
    mode_name: str = "h128_affine2_128",
) -> float:
    """Auto-budget and pin up to all 20 `L20..39` Hadamard QMM banks in unified GPU RAM (`~85.6 GB` on `128 GB M5 Max`,
    `0` swap, `0` per-step SSD `mx.load` / `mx.clear_cache` churn), caching `.safetensors` shards on first build so
    every cooperative yield/resume reloads all 20 layers in `< 6s`.
    """
    import mlx.core as mx  # type: ignore
    from exl3_mlx import qmm_moe  # type: ignore

    qmm_cache_dir.mkdir(parents=True, exist_ok=True)
    (qmm_cache_dir / ".metadata_never_index").touch()
    mx.set_cache_limit(256 << 20)
    tc = int(os.environ.get("EXL3_QMM_TOKEN_CHUNK", "256"))
    t0 = time.perf_counter()

    all_ws: list[tuple[int, Any]] = []
    for L_spec, pw in sorted(model.spec_weights.items()):
        all_ws.append((int(L_spec), pw.base))
    for L_suf in sorted(model.layers):
        all_ws.append((int(L_suf), model.weights[L_suf]))

    layer_ids = [lid for lid, _ in all_ws]
    bank_gb = estimate_qmm_bank_gb(mode_name, qmm_cache_dir)
    pinned_set, _streamed_set, pin_policy = resolve_pinned_qmm_layer_set(layer_ids, bank_gb=bank_gb)
    dev_info = _metal_device_info()
    rec_ws = int(dev_info.get("max_recommended_working_set_size") or 0)
    if rec_ws > 0 and hasattr(mx, "set_wired_limit"):
        # `HIGH-4` Fix: Cap wired limit at `min(0.92 * rec_ws, pinned_qmm + 14 GB)` so OS file cache is never starved
        wired_cap = min(int(rec_ws * 0.92), int((len(pinned_set) * bank_gb + 14.0) * 1e9))
        mx.set_wired_limit(max(256 << 20, wired_cap))
    print(f"[hybrid_qmm] QMM memory policy `{pin_policy}` -> pinning {sorted(pinned_set)}", flush=True)

    for L_id, W in all_ws:
        st_p = qmm_cache_dir / f"layer_{L_id:02d}_{mode_name}.safetensors"
        exp_n = int(W.config["n_routed_experts"]) if hasattr(W, "config") and "n_routed_experts" in W.config else None
        if L_id in pinned_set:
            bank = None
            src_tag = "built+cached"
            if st_p.is_file():
                try:
                    bank = load_pinned_qmm_bank_from_safetensors(
                        st_p,
                        mode_name=mode_name,
                        token_chunk=tc,
                        expected_n_exp=exp_n,
                    )
                    src_tag = "cached-safetensors"
                except Exception as exc:
                    print(f"[hybrid_qmm] warning: rebuilding corrupt cached {st_p.name} ({exc})", flush=True)
                    st_p.unlink(missing_ok=True)
            if bank is None:
                bank = qmm_moe.QMMExpertBank.from_stq_layer(W, mode_name=mode_name, pin_gpu=True, token_chunk=tc)
                qmm_moe.DiskStreamedQMMBank.from_bank(bank, st_p)
            W.qmm_bank = bank
            role = "core" if (24 <= L_id <= 35) else "non-core"
            print(
                f"[hybrid_qmm] pinned {role} L{L_id} {mode_name} ({bank.nbytes()/1e9:.2f} GB VRAM, {src_tag})",
                flush=True,
            )
        else:
            W.qmm_bank = qmm_moe.DiskStreamedQMMBank.from_stq_layer(
                W, mode_name=mode_name, st_path=st_p, token_chunk=tc
            )
            print(f"[hybrid_qmm] attached non-core L{L_id} mmap {mode_name} ({st_p.stat().st_size/1e9:.2f} GB)", flush=True)
        mx.clear_cache()
        gc.collect()

    return round(time.perf_counter() - t0, 1)


def find_latest_valid_checkpoint(ckpt_root: Path) -> Path | None:
    """Return highest `ckpt/step-XXXXXX` directory containing `state.json`, `optimizer.safetensors`, and `loop/loop_config.json`."""
    if not ckpt_root.is_dir():
        return None
    cands: list[tuple[int, Path]] = []
    for d in ckpt_root.iterdir():
        if not d.is_dir() or not d.name.startswith("step-"):
            continue
        suffix = d.name[len("step-"):]
        if not suffix.isdigit():
            continue
        if (d / "state.json").is_file() and (d / "optimizer.safetensors").is_file() and (d / "loop/loop_config.json").is_file():
            cands.append((int(suffix), d))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[-1][1]


def ensure_stage1_sushi_export(*, warmstart_s1_48: Path, s1_exp: Path, py_bin: Path, trainer: Path) -> Path:
    s1_exp.parent.mkdir(parents=True, exist_ok=True)
    if not (s1_exp / "loop.json").is_file():
        if (warmstart_s1_48 / "loop.json").is_file():
            if s1_exp.exists():
                shutil.rmtree(s1_exp)
            shutil.copytree(warmstart_s1_48, s1_exp)
        else:
            if s1_exp.exists():
                shutil.rmtree(s1_exp)
            subprocess.run(
                [str(py_bin), str(trainer / "tools/loop_export_sushi.py"), str(warmstart_s1_48), "--out", str(s1_exp)],
                env={**os.environ, "PYTHONPATH": f"{trainer / 'src'}:{trainer / 'tools'}"},
                check=True,
            )
    return s1_exp


def finalize_exports_from_completed_ckpt(
    *,
    final_ckpt: Path,
    steps: int,
    warmstart_s1_48: Path | None,
    s1_exp: Path,
    exp_full: Path,
    exp_wise: Path,
    complete_flag: Path,
    status_path: Path,
    py_bin: Path,
    trainer: Path,
    base_global_step: int = 48,
    stage_tag: str = "stage4",
    clean_stock_alphas: list[float] | None = None,
) -> dict[str, Any]:
    """CPU-only export finalizer (`HIGH-6` fix: recovers cleanly without loading 51 GiB QMM if final ckpt already saved)."""
    if warmstart_s1_48 is not None:
        ensure_stage1_sushi_export(warmstart_s1_48=warmstart_s1_48, s1_exp=s1_exp, py_bin=py_bin, trainer=trainer)
    if not (exp_full / "loop.json").is_file():
        if exp_full.exists():
            shutil.rmtree(exp_full)
        exp_full.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(py_bin), str(trainer / "tools/loop_export_sushi.py"), str(final_ckpt), "--out", str(exp_full)],
            env={**os.environ, "PYTHONPATH": f"{trainer / 'src'}:{trainer / 'tools'}"},
            check=True,
        )
    from layerstream.zero_regression_gate import export_clean_stock_wiseft_ds1214_loop

    for p in (str(trainer / "src"), str(trainer / "tools")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import loop_export_sushi as les  # type: ignore

    if warmstart_s1_48 is None:
        wise_report = export_clean_stock_wiseft_ds1214_loop(
            src_loop_bundle_dir=exp_full,
            out_dir=exp_wise,
            alpha=0.65,
            delta_rms_match=False,
        )
        les.check(exp_wise)
    else:
        wise_report = export_wiseft_sushi_loop_bundle(
            stage1_export_dir=s1_exp,
            stage4_export_dir=exp_full,
            out_wiseft_dir=exp_wise,
            trainer_root=trainer,
            alpha_new=0.65,
        )

    clean_stock_exports: dict[str, str] = {}
    for alpha_val in (clean_stock_alphas or []):
        a_tag = f"{int(round(float(alpha_val) * 100)):03d}"
        out_cs = exp_full.parent / f"{stage_tag}_cleanstock_wiseft_{a_tag}_step-{base_global_step + steps:06d}"
        export_clean_stock_wiseft_ds1214_loop(
            src_loop_bundle_dir=exp_full,
            out_dir=out_cs,
            alpha=float(alpha_val),
            delta_rms_match=False,
        )
        les.check(out_cs)
        clean_stock_exports[f"{float(alpha_val):.2f}"] = str(out_cs)

    done_payload = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "steps": steps,
        "global_step": base_global_step + steps,
        "from_clean_stock": warmstart_s1_48 is None,
        f"{stage_tag}_full_export": str(exp_full),
        f"{stage_tag}_wiseft_065_export": str(exp_wise),
        "clean_stock_wiseft_exports": clean_stock_exports,
        "wiseft_report": wise_report,
    }
    complete_flag.parent.mkdir(parents=True, exist_ok=True)
    complete_flag.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
    write_live_status(
        status_path,
        "ALL_DONE",
        f"Completed DeepSeek-V4.1-Flash-1214 {stage_tag.upper()} ({steps}/{steps} steps) + verified 0.65/0.35 WiSE-FT Sushi export!",
        done_payload,
    )
    return done_payload


def export_wiseft_sushi_loop_bundle(
    *,
    stage1_export_dir: Path,
    stage4_export_dir: Path,
    out_wiseft_dir: Path,
    trainer_root: Path | None = None,
    alpha_new: float = 0.65,
) -> dict[str, Any]:
    """Interpolate BOTH `core` (`L24..35`) and `coda` (`L36..37`) in `F32`, refresh `adapter_sha256`, and verify bundle."""
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from run_stage_next_mistral5_and_ds1214 import interpolate_lora_safetensors_wiseft

    if out_wiseft_dir.exists():
        shutil.rmtree(out_wiseft_dir)
    shutil.copytree(stage4_export_dir, out_wiseft_dir)

    lj_p = out_wiseft_dir / "loop.json"
    lj = json.loads(lj_p.read_text(encoding="utf-8"))
    lj["lora_round"] = "sushi"

    part_reports: dict[str, Any] = {}
    for part in ("core", "coda"):
        s1_st = stage1_export_dir / part / "adapter.safetensors"
        s4_st = stage4_export_dir / part / "adapter.safetensors"
        out_st = out_wiseft_dir / part / "adapter.safetensors"
        if not s4_st.is_file():
            continue
        if not s1_st.is_file():
            raise FileNotFoundError(f"Missing warm-start `{part}/adapter.safetensors` in {stage1_export_dir}")
        rep = interpolate_lora_safetensors_wiseft(
            base_ckpt_safetensors=s1_st,
            new_ckpt_safetensors=s4_st,
            out_safetensors=out_st,
            alpha_new=alpha_new,
        )
        new_sha = hashlib.sha256(out_st.read_bytes()).hexdigest()
        acfg_p = out_wiseft_dir / part / "adapter_config.json"
        if acfg_p.is_file():
            acfg = json.loads(acfg_p.read_text(encoding="utf-8"))
            acfg["adapter_sha256"] = new_sha
            acfg_p.write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")
        if isinstance(lj.get("adapters"), dict) and isinstance(lj["adapters"].get(part), dict):
            lj["adapters"][part]["adapter_sha256"] = new_sha
        part_reports[part] = {**rep, "adapter_sha256": new_sha}

    lj_p.write_text(json.dumps(lj, indent=2) + "\n", encoding="utf-8")

    if trainer_root is not None and (trainer_root / "tools/loop_export_sushi.py").is_file():
        for p in (str(trainer_root / "src"), str(trainer_root / "tools")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import loop_export_sushi as les  # type: ignore

        les.check(out_wiseft_dir)

    return {"alpha_new": alpha_new, "parts": part_reports, "bundle": str(out_wiseft_dir)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-train-jsonl", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("/Users/jasontitus/xray_ds1214_stage4_m5"))
    ap.add_argument("--trainer-root", type=Path, default=Path("~/experiments/mlx-stq-trainer"))
    ap.add_argument("--view-dir", type=Path, default=Path("~/experiments/layerstream/local_loop_1214/view_1214"))
    ap.add_argument("--pack-dir", type=Path, default=Path("~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"))
    ap.add_argument("--qmm-cache-dir", type=Path, default=Path("~/experiments/layerstream/local_loop_1214/qmm_cache_h128_b2"))
    ap.add_argument("--py-bin", type=Path, default=Path("~/experiments/inkling-adaptive-loop/.venv/bin/python"))
    ap.add_argument("--warmstart-s1-48", type=Path, default=None)
    ap.add_argument("--warmstart-stage4", type=Path, default=None, help="Stage-4 Sushi export dir for Stage-5 NAX top-off")
    ap.add_argument("--base-global-step", type=int, default=48)
    ap.add_argument("--stage-tag", default="stage4")
    ap.add_argument("--holdout-bench-jsonl", type=Path, default=None)
    ap.add_argument("--ret-source-jsonl", type=Path, default=Path("~/experiments/layerstream/local_loop_1214/make_loop_win_v2/multi_angle_corpus/rows.full_v41_recipe.clean.jsonl"))
    ap.add_argument("--existing-entry-root", type=Path, action="append", default=None)
    ap.add_argument("--holdout-jsonl", type=Path, action="append", default=None)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--rows-per-step", type=int, default=6)
    ap.add_argument("--lora-lr", type=float, default=1.5e-5)
    ap.add_argument("--lam-kl", type=float, default=0.06)
    ap.add_argument("--kl-on-all", action="store_true", help="Enable frozen-Stock T=1 Top-K KL anchor on 100%% of supervised + retention rows (zero-regression mode)")
    ap.add_argument("--kl-stride", type=int, default=64, help="KL stride across steps/tokens (pass 1 for dense zero-regression anchoring)")
    ap.add_argument("--ret-frac", type=float, default=0.15, help="Retention draw fraction (default: 0.15; 0.25 recommended for zero-regression)")
    ap.add_argument("--from-clean-stock", action="store_true", help="Train directly from Clean Stock (zero gates + zero LoRA) instead of chained prior-stage warmstart")
    ap.add_argument("--clean-stock-wiseft-alphas", default="", help="Comma-separated Clean-Stock WiSE-FT alphas to export (e.g. '0.15,0.25,0.35,0.50')")
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--start-floor-gb", type=float, default=35.0)
    ap.add_argument("--stop-floor-gb", type=float, default=18.0)
    ap.add_argument("--phase", choices=("encode", "precache", "train", "all"), default="all")
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--yield-on-gpu-waiter", action="store_true")
    ap.add_argument("--own-lock-job", default="m5-ds1214-stage4")
    ap.add_argument("--gpu-lock-queue-dir", type=Path, default=None)
    args = ap.parse_args()

    assert_not_mac_studio(allow_studio=False)
    for _bad_env in ("MLX_METAL_GPU_ARCH", "EXL3_CPU_LORA_DW", "EXL3_ANE_ASYNC_TEACHER"):
        os.environ.pop(_bad_env, None)
    if args.encode_only:
        args.phase = "encode"

    root = args.root.expanduser().resolve()
    trainer = args.trainer_root.expanduser().resolve()
    view = args.view_dir.expanduser().resolve()
    pack = args.pack_dir.expanduser().resolve()
    qmm_cache = args.qmm_cache_dir.expanduser().resolve()
    # CRITICAL: Do NOT call `.resolve()` on `.venv/bin/python` — dereferencing the symlink bypasses `pyvenv.cfg`!
    py_bin = Path(os.path.abspath(args.py_bin.expanduser()))
    s4_dir = root / "stage4_balanced_b20"
    entries_s4 = root / "entries_stage4_balanced"
    s4_run_dir = root / "stage4_balanced_run"
    status_path = root / "logs/live_status.json"

    stage_tag = str(args.stage_tag or "stage4").strip()
    base_gstep = 0 if args.from_clean_stock else int(args.base_global_step)
    if args.from_clean_stock:
        warmstart_s1_48 = None
        ws_info = {"kind": "clean_stock_zero", "step": 0, "path": None}
    elif args.warmstart_stage4 is not None:
        warmstart_s1_48 = args.warmstart_stage4.expanduser().resolve()
        ws_info = verify_untainted_stage4_warmstart(warmstart_s1_48)
        if base_gstep == 48:
            base_gstep = 112
        if stage_tag == "stage4":
            stage_tag = "stage5"
    else:
        warmstart_s1_48 = (
            args.warmstart_s1_48.expanduser().resolve()
            if args.warmstart_s1_48 is not None
            else (root / "warmstart/step-000048").resolve()
        )
        ws_info = verify_untainted_stage1_step48_warmstart(warmstart_s1_48)
    holdout_bench = (
        args.holdout_bench_jsonl.expanduser().resolve()
        if args.holdout_bench_jsonl is not None
        else (root / "holdouts/all_sealed_holdouts_code_only.jsonl").resolve()
    )
    ret_source = args.ret_source_jsonl.expanduser().resolve()

    for label, req_p in (
        ("clean_train_jsonl", args.clean_train_jsonl.expanduser()),
        ("trainer_root", trainer),
        ("view_dir", view),
        ("pack_dir", pack),
        ("py_bin", py_bin),
        *((("warmstart_s1_48", warmstart_s1_48),) if warmstart_s1_48 is not None else ()),
        ("holdout_bench_jsonl", holdout_bench),
        ("ret_source_jsonl", ret_source),
    ):
        if not req_p.exists():
            raise FileNotFoundError(f"Preflight missing required asset `{label}`: {req_p}")

    extra_holdouts = [
        Path(p).expanduser().resolve()
        for p in (
            args.holdout_jsonl
            if args.holdout_jsonl is not None
            else [
                root / "holdouts/dev40_panel.jsonl",
                root / "holdouts/val_m4_20.jsonl",
                root / "holdouts/val_m3_36.jsonl",
                root / "holdouts/val_holdout_cpu_xray_12.jsonl",
            ]
        )
    ]
    for hp in extra_holdouts:
        if not hp.is_file():
            raise FileNotFoundError(f"Preflight missing required holdout suite JSONL: {hp}")

    # Put `entries_s4` FIRST in priority order (`HIGH-2` fix)!
    prior_roots = dedup_entry_roots([
        entries_s4,
        *([Path(p).expanduser().resolve() for p in args.existing_entry_root] if args.existing_entry_root else []),
        *discover_default_entry_roots(root),
    ])

    for _p in (str(trainer / "src"), str(trainer / "tools")):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    # PHASE 1: CPU Encode + 4-Suite Decontamination + Engram Sidecars
    if args.phase in ("encode", "all"):
        write_live_status(status_path, "ENCODE", "Encoding Stage-4 B20 rows, 4-suite decontaminating sup+ret, and building CPU sidecars...")
        manifest = encode_and_verify_ds1214_stage4_rows(
            clean_train_jsonl=args.clean_train_jsonl.expanduser().resolve(),
            trainer_root=trainer,
            view_dir=view,
            pack_dir=pack,
            out_stage_dir=s4_dir,
            holdout_bench_jsonl=holdout_bench,
            py_bin=py_bin,
            existing_entry_roots=prior_roots,
            extra_holdout_jsonls=extra_holdouts,
            ret_source_jsonl=ret_source,
        )
        write_live_status(status_path, "ENCODE_DONE", f"Encoded {manifest['encoded_clean_rows']} clean Stage-4 rows ({manifest['new_b20_keys_needed']} new B20 keys needed).", manifest)
        print(json.dumps(manifest, indent=2), flush=True)
        if args.phase == "encode":
            return 0

    # PHASE 2: Cooperative L0-20 B20 Pre-Caching (NOTE: do NOT touch `.metadata_never_index` before `MlxPrefixWriter`! `BLOCKER-1`)
    if args.phase in ("precache", "all"):
        needed_keys_p = s4_dir / "keys_needed.txt"
        needed_keys = [k.strip() for k in needed_keys_p.read_text(encoding="utf-8").split() if k.strip()] if needed_keys_p.is_file() else []
        if needed_keys:
            cmd_b20 = [
                str(py_bin),
                str(SCRIPT_DIR / "produce_b20_stq270_cooperative.py"),
                "--trainer-root",
                str(trainer),
                "--view",
                str(view),
                "--rows",
                str(s4_dir / "stage4_rows.npz"),
                "--sidecars",
                str(s4_dir / "sidecars"),
                "--keys",
                str(needed_keys_p),
                "--out",
                str(entries_s4),
                "--group-tokens",
                "73728",
                "--max-group-rows",
                "24",
                "--prefetch",
                "6",
                "--start-floor-gb",
                str(args.start_floor_gb),
                "--stop-floor-gb",
                str(args.stop_floor_gb),
                "--run-id",
                "mlx-b20-stage4-m5-coop",
                "--own-lock-job",
                args.own_lock_job,
            ]
            for eroot in prior_roots:
                cmd_b20.extend(["--existing-entry-root", str(eroot)])
            if args.yield_on_gpu_waiter:
                cmd_b20.append("--yield-on-gpu-waiter")
            if args.gpu_lock_queue_dir is not None:
                cmd_b20.extend(["--gpu-lock-queue-dir", str(args.gpu_lock_queue_dir)])
            proc = subprocess.run(cmd_b20, check=False)
            if proc.returncode == EXIT_COOPERATIVE_YIELD:
                write_live_status(status_path, "PRECACHE_YIELDED", "Cooperatively yielded M5 Max GPU lock during B20 pre-cache to queued scorer.")
                return EXIT_COOPERATIVE_YIELD
            if proc.returncode != 0:
                raise RuntimeError(f"produce_b20_stq270_cooperative.py failed with rc={proc.returncode}")
        if args.phase == "precache":
            return 0

    # PHASE 3: Cooperative Resumable L21-39 LoopSFT Training + Verified WiSE-FT Export
    complete_flag = s4_run_dir / f"{stage_tag.upper()}_COMPLETE.json"
    s1_exp = root / f"exports/donor_step-{base_gstep:06d}" if base_gstep != 48 else (root / "exports/step-000048")
    exp_full = root / f"exports/{stage_tag}_step-{base_gstep + args.steps:06d}"
    exp_wise = root / f"exports/{stage_tag}_wiseft_065_step-{base_gstep + args.steps:06d}"
    if complete_flag.is_file() and (exp_wise / "loop.json").is_file():
        print(f"{stage_tag} already complete: {exp_wise}", flush=True)
        return 0

    cs_alphas = [
        float(tok.strip())
        for tok in str(args.clean_stock_wiseft_alphas or "").split(",")
        if tok.strip()
    ]

    # `HIGH-6` Fix: If final ckpt already exists from a prior interrupted export, finish exports on CPU with 0 GPU load!
    latest_ckpt = find_latest_valid_checkpoint(s4_run_dir / "ckpt")
    if latest_ckpt is not None:
        st_prev = json.loads((latest_ckpt / "state.json").read_text(encoding="utf-8"))
        if int(st_prev.get("step") or 0) >= args.steps:
            finalize_exports_from_completed_ckpt(
                final_ckpt=latest_ckpt,
                steps=args.steps,
                warmstart_s1_48=warmstart_s1_48,
                s1_exp=s1_exp,
                exp_full=exp_full,
                exp_wise=exp_wise,
                complete_flag=complete_flag,
                status_path=status_path,
                py_bin=py_bin,
                trainer=trainer,
                base_global_step=base_gstep,
                stage_tag=stage_tag,
                clean_stock_alphas=cs_alphas,
            )
            return 0

    ignore_subs = make_ignore_substrings(args.own_lock_job)
    if args.yield_on_gpu_waiter:
        waiters_pre = detect_pending_gpu_lock_waiters(args.gpu_lock_queue_dir, ignore_substrings=ignore_subs)
        if waiters_pre:
            write_live_status(status_path, "TRAIN_YIELDED_BEFORE_LOAD", f"Yielding GPU lock before model load to {waiters_pre}")
            return EXIT_COOPERATIVE_YIELD

    # Configure fast routing & QMM prefetch env BEFORE importing `mlx.core` (`MEDIUM-1`)
    install_fast_l20_qmm_and_env(qmm_cache_dir=qmm_cache, trainer_root=trainer)

    import mlx.core as mx  # type: ignore
    from exl3_mlx import block, loop as LP, loop_sft as S, qmm_moe, stq_metal_xray, stqtrain as T  # type: ignore

    all_roots = dedup_entry_roots([entries_s4, *prior_roots])
    idx = index_valid_b20_entries(all_roots)

    s4_clean = [json.loads(ln) for ln in (s4_dir / "stage4_rows.clean.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    sup_bound = [dict(r, entry=idx[T.tokens_hex(r["input_ids"][:-1])]) for r in s4_clean if T.tokens_hex(r["input_ids"][:-1]) in idx]
    if len(sup_bound) != len(s4_clean):
        raise RuntimeError(f"Missing B20 entries after pre-caching: bound {len(sup_bound)}/{len(s4_clean)} rows!")

    ret_clean_p = s4_dir / "stage4_ret_rows.clean.jsonl"
    ret_clean = [json.loads(ln) for ln in ret_clean_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ret_bound = [
        dict(r, entry=idx[T.tokens_hex(r["input_ids"][:-1])])
        for r in ret_clean
        if len(r["input_ids"]) <= 12288 and T.tokens_hex(r["input_ids"][:-1]) in idx
    ]
    if len(ret_bound) != len(ret_clean) or len(ret_bound) < 16:
        raise RuntimeError(
            f"Retention B20 entry parity mismatch (`LOW-2`): bound {len(ret_bound)}/{len(ret_clean)} rows (expected all >=16)!"
        )

    # Fixed deterministic shuffle -> identical `rows_digest` across all cooperative checkpoint resumes!
    rng = random.Random(121476)
    rng.shuffle(sup_bound)

    _ACTIVE_OBJECTIVE_BOOST["think_end"] = 1.0
    _ACTIVE_OBJECTIVE_BOOST["code"] = 1.45
    _ACTIVE_OBJECTIVE_BOOST["kl_on_all"] = bool(args.kl_on_all)
    _ACTIVE_OBJECTIVE_BOOST["skip_sup_teacher"] = not bool(args.kl_on_all)
    mx.set_cache_limit(256 << 20)
    stq_metal_xray.install()

    write_live_status(status_path, "TRAIN_LOAD_MODEL", f"Loading L21-39 LoopModel + Hybrid h128_affine2_128 QMM banks ({len(sup_bound)} sup + {len(ret_bound)} ret rows)...")
    spec = LP.LoopSpec(
        24, 36, passes=3, lora_mode="stem", entry_rank=64,
        seed=4242, lora_rank=16, coda_lora_layers=2, b_init_scale=8.0, delta_rms_match=False,
    )
    model = LP.LoopModel(str(view), spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    model.keep_ffn_side = True
    model.keep_attn_side = False
    model.fast_spec_batch = True
    model.stop_id = 128822
    model.eos_id = 1
    model.control = True
    model.passes = 1
    qmm_load_s = attach_hybrid_qmm_banks(model, qmm_cache_dir=qmm_cache, mode_name="h128_affine2_128")
    model.set_loop(model.new_loop(sites=block.SITES))

    if args.yield_on_gpu_waiter:
        waiters_after_load = detect_pending_gpu_lock_waiters(args.gpu_lock_queue_dir, ignore_substrings=ignore_subs)
        if waiters_after_load:
            del model
            qmm_moe.clear_qmm_cache()
            mx.clear_cache()
            gc.collect()
            write_live_status(status_path, "TRAIN_YIELDED_AFTER_LOAD", f"Yielding GPU lock immediately after model load to {waiters_after_load}")
            return EXIT_COOPERATIVE_YIELD

    s4_run_dir.mkdir(parents=True, exist_ok=True)
    cfg = S.SFTConfig(
        steps=args.steps,
        rows_per_step=args.rows_per_step,
        pass_tokens=8192,
        max_train_passes=3,
        ret_frac=float(args.ret_frac),
        lora_lr=args.lora_lr,
        lam_kl=args.lam_kl,
        kl_on_all=bool(args.kl_on_all),
        kl_window=1024,
        kl_stride=max(1, int(args.kl_stride)),
        lam_stop=0.0,
        guard_eos=False,
        scale=2.0,
        seed=7676,
        control=True,
        warmstart_loop=str(warmstart_s1_48) if warmstart_s1_48 is not None else None,
        pack_bfd=True,
        indep_cursors=True,
        deterministic_ret=True,
        lora_round="sushi",
    )

    if warmstart_s1_48 is not None:
        ensure_stage1_sushi_export(warmstart_s1_48=warmstart_s1_48, s1_exp=s1_exp, py_bin=py_bin, trainer=trainer)

    yielded = False
    final_saved_ckpt: Path | None = None
    with (s4_run_dir / "log.jsonl").open("a", encoding="utf-8") as log_f:
        tr = S.LoopSFT(
            model,
            sup_bound,
            ret_bound,
            cfg,
            s4_run_dir,
            log=lambda ev: (log_f.write(json.dumps(ev, default=float) + "\n"), log_f.flush()),
        )
        try:
            if latest_ckpt is not None:
                st_loaded = tr.load(latest_ckpt)
                log_f.write(json.dumps({"event": "resume", "step": tr.step, "ckpt": str(latest_ckpt), "adam_t": st_loaded.get("adam_t")}) + "\n")
                log_f.flush()
                write_live_status(
                    status_path,
                    "TRAIN_RESUMED",
                    f"Resumed Stage-4 LoopSFT from step {tr.step}/{args.steps} ({latest_ckpt.name}, QMM load {qmm_load_s}s).",
                    {"step": tr.step, "total_steps": args.steps},
                )
            else:
                log_f.write(json.dumps({"event": "start", "warmstart": ws_info, "qmm_load_s": qmm_load_s}) + "\n")
                log_f.flush()

            while tr.step < args.steps:
                srec = tr.train_step()
                st_i = int(tr.step)
                log_f.write(json.dumps(srec, default=float) + "\n")
                log_f.flush()

                saved_this_step: Path | None = None
                if st_i in (args.steps // 2, args.steps):
                    saved_this_step = tr.save({"stage": stage_tag, f"{stage_tag}_step": st_i, "global_step": base_gstep + st_i})
                    if st_i == args.steps:
                        final_saved_ckpt = saved_this_step
                    out_e = (root / f"exports/{stage_tag}_step-{base_gstep + st_i:06d}") if st_i != args.steps else exp_full
                    if out_e.exists():
                        shutil.rmtree(out_e)
                    subprocess.run(
                        [str(py_bin), str(trainer / "tools/loop_export_sushi.py"), str(saved_this_step), "--out", str(out_e)],
                        env={**os.environ, "PYTHONPATH": f"{trainer / 'src'}:{trainer / 'tools'}"},
                        check=True,
                    )
                elif args.ckpt_every > 0 and (st_i % args.ckpt_every == 0):
                    saved_this_step = tr.save({"stage": stage_tag, f"{stage_tag}_step": st_i, "global_step": base_gstep + st_i})

                write_live_status(
                    status_path,
                    "TRAINING",
                    f"{stage_tag.upper()} step {st_i}/{args.steps} (global {base_gstep + st_i}): ce={srec.get('ce'):.4f} kl={srec.get('kl'):.4f} "
                    f"dt={srec.get('t_step_s'):.1f}s peak={srec.get('peak_gb'):.1f}GB",
                    {
                        "step": st_i,
                        "total_steps": args.steps,
                        "global_step": base_gstep + st_i,
                        "ce": srec.get("ce"),
                        "kl": srec.get("kl"),
                        "t_step_s": srec.get("t_step_s"),
                        "peak_gb": srec.get("peak_gb"),
                    },
                )

                if args.yield_on_gpu_waiter and st_i < args.steps:
                    waiters_step = detect_pending_gpu_lock_waiters(args.gpu_lock_queue_dir, ignore_substrings=ignore_subs)
                    if waiters_step:
                        if saved_this_step is None:
                            saved_this_step = tr.save({
                                "stage": stage_tag,
                                f"{stage_tag}_step": st_i,
                                "global_step": base_gstep + st_i,
                                "reason": "cooperative_yield",
                            })
                        log_f.write(
                            json.dumps({
                                "event": "cooperative_yield",
                                "step": st_i,
                                "ckpt": str(saved_this_step),
                                "waiters": waiters_step,
                            })
                            + "\n"
                        )
                        log_f.flush()
                        write_live_status(
                            status_path,
                            "TRAIN_COOPERATIVE_YIELD",
                            f"Saved exact checkpoint at step {st_i}/{args.steps} and yielding M5 Max GPU lock to {waiters_step}.",
                            {"step": st_i, "ckpt": str(saved_this_step), "waiters": waiters_step},
                        )
                        yielded = True
                        break
        finally:
            tr._ane_teacher.close()

    del tr, model
    qmm_moe.clear_qmm_cache()
    mx.clear_cache()
    gc.collect()

    if yielded:
        return EXIT_COOPERATIVE_YIELD

    if final_saved_ckpt is None:
        final_saved_ckpt = s4_run_dir / f"ckpt/step-{args.steps:06d}"
    finalize_exports_from_completed_ckpt(
        final_ckpt=final_saved_ckpt,
        steps=args.steps,
        warmstart_s1_48=warmstart_s1_48,
        s1_exp=s1_exp,
        exp_full=exp_full,
        exp_wise=exp_wise,
        complete_flag=complete_flag,
        status_path=status_path,
        py_bin=py_bin,
        trainer=trainer,
        base_global_step=base_gstep,
        stage_tag=stage_tag,
        clean_stock_alphas=cs_alphas,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
