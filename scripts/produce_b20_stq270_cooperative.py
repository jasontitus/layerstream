#!/usr/bin/env python3
"""Cooperative, byte-exact Boundary-20 STQ-2.7bpw GPU entry producer (`kv_ratio=2` at boundary 20).

Hardened against all adversarial audit findings:
  - `BLOCKER-1`: Never touches `.metadata_never_index` before `MlxPrefixWriter.__init__` creates `binding.json`
    (cleans any stray `.metadata_never_index` on an unbound dir first, then touches after `MlxPrefixWriter`).
  - `HIGH-2`: Requires BOTH `entry.json` AND `state.safetensors` (`boundary == 20`) when checking existing roots.
  - `HIGH-3`: Lowers `start_floor_gb` cleanly when resuming an already-bound cache dir (`binding.json` exists)
    so resumed quanta continue down to `stop_floor_gb` instead of failing mid-run with `DiskFloor`.
  - `HIGH-4`: Fails closed (`FileNotFoundError`) if any needed key is missing from `stage4_rows.npz` or `sidecars/`.
  - `MEDIUM-1`: Clears `MLX_METAL_GPU_ARCH` BEFORE importing `mlx.core`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gpu_lock_coop import (  # noqa: E402
    EXIT_COOPERATIVE_YIELD,
    assert_not_mac_studio,
    detect_pending_gpu_lock_waiters,
    make_ignore_substrings,
)


def _valid_b20_entry_dir(entry_dir: Path) -> bool:
    ej = entry_dir / "entry.json"
    st = entry_dir / "state.safetensors"
    if not (ej.is_file() and st.is_file()):
        return False
    try:
        meta = json.loads(ej.read_text(encoding="utf-8"))
        return int(meta.get("boundary", -1)) == 20
    except Exception:
        return False


def prepare_out_dir_for_mlx_prefix_writer(
    out_dir: Path,
    *,
    start_floor_gb: float,
    stop_floor_gb: float,
) -> float:
    """Prepare `out_dir` for `MlxPrefixWriter.__init__` without tripping `unbound nonempty prefix cache` (`BLOCKER-1`)
    or mid-resume `DiskFloor` (`HIGH-3`). Returns the effective `start_floor_gb` to pass to `MlxPrefixWriter`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    has_binding = (out_dir / "binding.json").is_file()
    if not has_binding:
        # `MlxPrefixWriter.__init__` requires an unbound dir to contain NO files other than `.lock`!
        stray_meta = out_dir / ".metadata_never_index"
        if stray_meta.is_file():
            stray_meta.unlink(missing_ok=True)
        return float(start_floor_gb)
    return float(max(stop_floor_gb, min(start_floor_gb, stop_floor_gb + 1.0)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trainer-root", required=True)
    ap.add_argument("--view", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--existing-entry-root", action="append", default=[])
    ap.add_argument("--group-tokens", type=int, default=24576)
    ap.add_argument("--max-group-rows", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=6)
    ap.add_argument("--run-id", default="mlx-b20-stage4-m5")
    ap.add_argument("--start-floor-gb", type=float, default=35.0)
    ap.add_argument("--stop-floor-gb", type=float, default=18.0)
    ap.add_argument("--yield-on-gpu-waiter", action="store_true")
    ap.add_argument("--own-lock-job", default="m5-ds1214-stage4")
    ap.add_argument("--gpu-lock-queue-dir", type=Path, default=None)
    a = ap.parse_args()

    assert_not_mac_studio(allow_studio=False)
    os.environ.pop("MLX_METAL_GPU_ARCH", None)

    ignore_subs = make_ignore_substrings(a.own_lock_job)
    if a.yield_on_gpu_waiter:
        waiters0 = detect_pending_gpu_lock_waiters(a.gpu_lock_queue_dir, ignore_substrings=ignore_subs)
        if waiters0:
            print(
                f"{time.strftime('%F %T')} [cooperative-yield] External GPU waiter queued before B20 load: {waiters0}",
                flush=True,
            )
            return EXIT_COOPERATIVE_YIELD

    troot = Path(os.path.expanduser(a.trainer_root)).resolve()
    for p in (str(troot / "src"), str(troot / "tools" / "prefix")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import mlx.core as mx  # type: ignore
    from exl3_mlx import block  # type: ignore
    from exl3_mlx.prefix import engram_rows as er  # type: ignore
    from exl3_mlx.prefix.producer import MlxPrefixProducer  # type: ignore
    from exl3_mlx.prefix.writer import MlxPrefixWriter, entry_name  # type: ignore
    from mlx_produce_test import MultiSidecar  # type: ignore

    # Verified 100% byte-exact (max_diff=0) on DeepSeek-V4.1-Flash-1214 STQ-2.7bpw
    block.set_fast(prefetch=a.prefetch, lazy_decode=True, expert_f32=False, expert_cache_gb=0.0, compile=True)

    view = Path(os.path.expanduser(a.view)).resolve()
    raw_cfg = json.loads((view / "config.json").read_text(encoding="utf-8"))
    config = raw_cfg.get("text_config", raw_cfg)
    mpath = view / "engram" / "engram-manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    token_map = er.load_token_map(view, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    out = Path(os.path.expanduser(a.out)).resolve()

    extra_roots = [
        Path(os.path.expanduser(r)).resolve()
        for r in (a.existing_entry_root or [])
        if Path(os.path.expanduser(r)).is_dir()
    ]
    all_check_roots = [out, *[r for r in extra_roots if r != out]]

    moved_f = out / ".moved_elsewhere"
    sidecars_dir = Path(os.path.expanduser(a.sidecars)).resolve()
    rows: dict[str, np.ndarray] = {}
    z_cur = np.load(os.path.expanduser(a.rows))

    def _entry_exists_anywhere(en: str) -> bool:
        return any(_valid_b20_entry_dir(rt / en) for rt in all_check_roots)

    def pending() -> tuple[list[str], list[str], list[str]]:
        all_keys = [k.strip() for k in Path(os.path.expanduser(a.keys)).read_text(encoding="utf-8").split() if k.strip()]
        ready_keys: list[str] = []
        moved = set(moved_f.read_text(encoding="utf-8").split()) if moved_f.exists() else set()
        todo: list[str] = []
        for k in all_keys:
            if f"row_{k}" not in z_cur.files:
                raise FileNotFoundError(f"FAIL-CLOSED B20 PRECACHE: key {k!r} missing from rows NPZ {a.rows}")
            if k not in rows:
                rows[k] = z_cur[f"row_{k}"].reshape(-1).astype(np.int64)
            en = entry_name(rows[k])
            already_done = _entry_exists_anywhere(en) or (en in moved)
            sc_p = sidecars_dir / f"sidecar_{k}.npz"
            if not already_done and not sc_p.is_file():
                raise FileNotFoundError(f"FAIL-CLOSED B20 PRECACHE: missing Engram sidecar {sc_p} for pending key {k!r}")
            ready_keys.append(k)
            if not already_done:
                todo.append(k)
        return all_keys, ready_keys, todo

    all_keys, ready_keys, todo = pending()
    if not todo:
        if (out / "binding.json").is_file():
            (out / ".metadata_never_index").touch()
        print(f"{time.strftime('%F %T')} B20 pre-cache already complete ({len(all_keys)}/{len(all_keys)} keys ready).", flush=True)
        return 0

    eff_start_floor = prepare_out_dir_for_mlx_prefix_writer(
        out,
        start_floor_gb=a.start_floor_gb,
        stop_floor_gb=a.stop_floor_gb,
    )
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    binding = {
        "producer": "mlx-stq",
        "producer_version": 2,
        "boundary": 20,
        "kv2": "empty-boundary20",
        "key": {"tokens": "input_ids[:-1]", "training": True, "checkpoint_blocks": True},
        "weights_format": "stq_270",
        "model": "DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw",
        "device": f"gpu (mlx {mx.__version__}, {chip})",
        "numerics": {"layers_0_19": "exl3_mlx.prefix.layers (spec port), kv0/kv1 from L14 ratio 2"},
    }
    w = MlxPrefixWriter(
        str(out),
        binding,
        run_id=a.run_id,
        host_id=platform.node(),
        producer="mlx-stq",
        producer_class="mlx-stq/" + "-".join(chip.lower().split()),
        start_floor_gb=eff_start_floor,
        stop_floor_gb=a.stop_floor_gb,
        allow_studio=False,
    )
    # CRITICAL (`BLOCKER-1`): touch `.metadata_never_index` ONLY AFTER `MlxPrefixWriter` writes `binding.json`!
    (out / ".metadata_never_index").touch()

    print(
        f"{time.strftime('%F %T')} total_keys={len(all_keys)} ready={len(ready_keys)} todo={len(todo)} "
        f"on {chip} (fast_exact=ON, group_tokens={a.group_tokens}, max_group_rows={a.max_group_rows}, start_floor_gb={eff_start_floor})",
        flush=True,
    )

    def next_group(todo_list: list[str]) -> list[str]:
        g: list[str] = []
        n = 0
        for k in todo_list:
            t = len(rows[k])
            if g and (len(g) >= a.max_group_rows or n + t > a.group_tokens):
                break
            g.append(k)
            n += t
        return g

    while True:
        if a.yield_on_gpu_waiter:
            waiters = detect_pending_gpu_lock_waiters(a.gpu_lock_queue_dir, ignore_substrings=ignore_subs)
            if waiters:
                mx.clear_cache()
                print(
                    f"{time.strftime('%F %T')} [cooperative-yield] Releasing GPU lock for queued scorer: {waiters}",
                    flush=True,
                )
                return EXIT_COOPERATIVE_YIELD

        all_keys, ready_keys, todo = pending()
        g = next_group(todo)
        if not g:
            break
        toks = [rows[k] for k in g]
        sides = [
            er.SidecarRows(sidecars_dir / f"sidecar_{k}.npz", rows[k], token_map, config, layout, msha)
            for k in g
        ]
        prod = MlxPrefixProducer(
            str(view),
            config,
            globals_path=str(view / "model-globals.safetensors"),
            engram_source=MultiSidecar(sides, config["engram_layer_ids"]),
            token_map=token_map,
            layout=layout,
            boundary=20,
        )
        t0 = time.monotonic()
        hs, pres, sts = prod.run(toks, log=lambda m: None)
        for k, side, h, pre, st in zip(g, sides, hs, pres, sts):
            en = entry_name(rows[k])
            if _entry_exists_anywhere(en):
                continue
            state = MlxPrefixProducer.entry_state(h, pre, st)
            w.put(
                rows[k],
                state,
                group_rows=toks,
                engram_source={"sidecar_sha256": side.receipt["key"]},
                numerics={"per_sequence": True},
            )
            (out / en / ".metadata_never_index").touch()
        dt = time.monotonic() - t0
        ntok = sum(len(t) for t in toks)
        done_now = sum(1 for k in ready_keys if _entry_exists_anywhere(entry_name(rows[k])))
        print(
            f"{time.strftime('%F %T')} group: {len(g)} rows / {ntok} tokens in {dt:.1f}s "
            f"({dt / max(ntok, 1) * 1000:.2f} ms/token, {ntok / max(dt, 1e-3):.0f} tok/s) "
            f"progress={done_now}/{len(all_keys)} keys {','.join(g[:4])}...",
            flush=True,
        )
        del hs, pres, sts, prod
        mx.clear_cache()

        if a.yield_on_gpu_waiter:
            waiters = detect_pending_gpu_lock_waiters(a.gpu_lock_queue_dir, ignore_substrings=ignore_subs)
            if waiters:
                print(
                    f"{time.strftime('%F %T')} [cooperative-yield] Group saved; yielding GPU lock to queued scorer: {waiters}",
                    flush=True,
                )
                return EXIT_COOPERATIVE_YIELD

    print(f"{time.strftime('%F %T')} B20 pre-cache done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
