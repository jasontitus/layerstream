"""Import one or more completed DeepSeek layer-39 state producers locally."""

import shutil
from pathlib import Path

from . import deepseek_eval as ev
from .deepseek_data import ENCODING
from .telemetry import json_file


def stage_states(source, out, dataset, config, binding, quota_gb, progress):
    """Reassemble producer outputs in the consumer's order, even on a suffix-only machine."""
    root = Path(source).expanduser().resolve(strict=True)
    receipts = [root / "deepseek_states.json"]
    if not receipts[0].is_file():
        receipts = sorted(root.glob("*/deepseek_states.json"))
    if not receipts:
        raise ValueError("No DeepSeek producer receipts found")
    prefix = None
    available = {}
    roles = {}
    for receipt in receipts:
        folder = receipt.parent
        record = json_file(receipt, {})
        if (
            record.get("encoding") != ENCODING
            or not record.get("prefix")
            or any(record.get(k) != v for k, v in binding.items())
            or (prefix is not None and prefix != record["prefix"])
        ):
            raise ValueError("Incompatible DeepSeek model, prefix, encoding or engine")
        prefix = record["prefix"]
        for split in ("train", "validation"):
            for key in record[split]:
                if roles.setdefault(key, split) != split:
                    raise ValueError("Conflicting training and validation rows across producers")
        for key, checksum in record["states"].items():
            previous = available.setdefault(key, (folder, checksum))
            if previous[1] != checksum:
                raise ValueError("Conflicting DeepSeek state checksums across producers")

    pending = {}
    for split, examples in (("train", dataset.train), ("validation", dataset.val)):
        for ex in examples:
            key = ex.cache_key
            if roles.get(ev.row_key(ex)) != split or key not in available:
                raise ValueError(f"Missing or reassigned DeepSeek {split} row {ex.example_id}")
            folder, checksum = available[key]
            path = folder / "states" / key / "state.safetensors"
            if not path.resolve(strict=True).is_relative_to(root):
                raise ValueError("Linked DeepSeek state outside producer root")
            pending[key] = path, checksum, len(ex.input_ids) - 1

    size = sum(p.stat().st_size for p, _, _ in pending.values())
    if size > quota_gb * 2**30 or size > shutil.disk_usage(out).free:
        raise OSError("Insufficient disk space or quota for DeepSeek training states")
    for i, (key, (src, checksum, n)) in enumerate(pending.items(), 1):
        dest = out / "states" / key / "state.safetensors"
        dest.parent.mkdir(parents=True)
        shutil.copyfile(src, dest)
        if ev.sha(dest) != checksum:
            raise ValueError("DeepSeek state checksum mismatch")
        ev._verify_state(dest, n, config)
        progress(i, len(pending))
    return prefix
