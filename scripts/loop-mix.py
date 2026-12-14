"""Vary the strength of a completed T=6 update without rerunning backpropagation."""

import argparse
import json
import math
import runpy
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from layerstream.deepseek_eval import sha

verify = runpy.run_path(str(Path(__file__).with_name("progress-1017.py")))["verify"]


def read(path):
    return json.loads(path.read_text())


def blend(a, b, strength):
    if not math.isfinite(strength) or not 0 <= strength <= 2:
        raise ValueError("Expected a scale between zero and two")
    if a.keys() != b.keys():
        raise ValueError("Different adapter targets")
    result = {}
    for key, x in a.items():
        y = b[key]
        if x.shape != y.shape or x.dtype != np.float32 or y.dtype != x.dtype:
            raise ValueError(f"Incompatible tensors for {key}")
        value = x + (y - x) * np.float32(strength)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite tensor")
        result[key] = value
    return result


def mix(parent, trained, out, scales):
    if set(scales) != {"entry", "core", "coda"} or any(not 0 <= v <= 2 for v in scales.values()):
        raise ValueError("Provide three finite scales between zero and two")
    left, right = (root / "fit-6" / "adapter" for root in (parent, trained))
    original, candidate = verify(left, 6), verify(right, 6)
    base = read(left / "loop.json")
    meta = read(right / "loop.json")
    for key in (
        "format",
        "passes",
        "core",
        "coda",
        "lora_rank",
        "lora_scale",
        "lora_round",
        "entry_rank",
        "delta_rms_match",
    ):
        if meta[key] != base[key]:
            raise ValueError(f"Different {key}")
    for group in ["core", "coda"]:
        a, b = (read(root / group / "adapter_config.json") for root in [left, right])
        for key in (
            "base_identity",
            "engine_semantics",
            "targets",
            "adapter_layers",
            "rank",
            "alpha",
        ):
            if a[key] != b[key]:
                raise ValueError(f"Incompatible {group} {key}")
    source = dict(kind="parameter_mix", parent=original, trained=candidate, scales=scales)
    dest = out / "fit-6" / "adapter"
    dest.mkdir(parents=True, exist_ok=False)
    for group, scale in scales.items():
        name = "entry.safetensors" if group == "entry" else group + "/adapter.safetensors"
        path = dest / name
        path.parent.mkdir(exist_ok=True)
        if scale in (0, 1):
            shutil.copyfile((left if scale == 0 else right) / name, path)
        else:
            save_file(blend(load_file(left / name), load_file(right / name), scale), path)
        checksum = sha(path)
        if group == "entry":
            meta["entry_sha256"] = checksum
        else:
            meta["adapters"][group]["adapter_sha256"] = checksum
            config = read(right / group / "adapter_config.json")
            config["adapter_sha256"] = checksum
            config["training"] = source
            (dest / group / "adapter_config.json").write_text(json.dumps(config, indent=2))
    meta["source"] = source
    (dest / "loop.json").write_text(json.dumps(meta, indent=2))
    verify(dest, 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "trained", "out"):
        parser.add_argument(arg, type=Path)
    groups = ("entry", "core", "coda")
    for name in groups:
        parser.add_argument("--" + name, type=float, default=1.0)
    args = parser.parse_args()
    mix(args.parent, args.trained, args.out, {name: getattr(args, name) for name in groups})
