"""Build a verified Sushi model directory from matching local shards and resumable downloads."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
REV = "85ac663033b6df19c8fed4fb820b0fd21266d435"
GIB = 2**30
WORKER_FILES = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "model-globals.safetensors",
    "model-trunk-39.safetensors",
    "model-layer-39.safetensors",
}


def check(path, info):
    if not path.is_file() or path.stat().st_size != info["size"]:
        raise ValueError(f"Missing or wrong size: {path}")
    if "lfs" in info:
        hasher, expected = hashlib.sha256(), info["lfs"]["sha256"]
    else:
        hasher, expected = hashlib.sha1(f"blob {info['size']}\0".encode()), info["blobId"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, lambda: hasher).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--download", action="store_true")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--core", action="store_true", help="Skip optional MTP, loop and artwork files"
    )
    subset.add_argument("--extras", action="store_true", help="Stage only optional files")
    subset.add_argument(
        "--suffix-only",
        action="store_true",
        help="Stage only the seven files for layer-39 training with precomputed states",
    )
    args = parser.parse_args()
    manifest = json.loads(
        args.manifest.read_bytes()
        if args.manifest
        else subprocess.check_output(
            ["curl", "-fsSL", f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"]
        )
    )
    if manifest["sha"] != REV or len(manifest["siblings"]) != 109 or manifest["id"] != REPO:
        raise ValueError("Expected the pinned DeepSeek STQ 1.75 pack manifest")
    dest = args.dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    missing = []
    files = []
    for info in manifest["siblings"]:
        if args.suffix_only and info["rfilename"] not in WORKER_FILES:
            continue
        extra = info["rfilename"].startswith(("assets/", "loop/", "model-mtp-"))
        if (args.core and extra) or (args.extras and not extra):
            continue
        files.append(info)
    if args.suffix_only and {f["rfilename"] for f in files} != WORKER_FILES:
        raise ValueError("Incomplete DeepSeek layer-39 worker manifest")
    for info in files:
        name = info["rfilename"]
        target = dest / name
        if not target.parent.resolve().is_relative_to(dest):
            raise ValueError("Invalid model path")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            check(target, info)
        elif args.reuse and (args.reuse / name).is_file():
            source = (args.reuse / name).resolve(strict=True)
            check(source, info)
            if sys.platform == "darwin" and source.stat().st_dev == dest.stat().st_dev:
                # Copy-on-write only. Never fall back to a 117 GiB physical copy.
                import ctypes

                clone = ctypes.CDLL(None, use_errno=True).clonefile
                if clone(os.fsencode(source), os.fsencode(target), 0):
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err), str(target))
            else:
                target.symlink_to(source)
        else:
            part = target.with_name(target.name + ".partial")
            if part.is_symlink():
                raise ValueError("Refusing a linked partial file")
            remaining = info["size"] - (part.stat().st_size if part.exists() else 0)
            if remaining < 0:
                raise ValueError(f"Oversized partial: {part}")
            missing.append((target, part, info, remaining))
    need = sum(x[-1] for x in missing)
    free = shutil.disk_usage(dest).free
    print(
        f"{len(files) - len(missing)} files verified, {need / GIB:.2f} GiB remaining, {free / GIB:.2f} GiB free",
        flush=True,
    )
    if not args.download:
        return
    if need + 20 * GIB > free:
        raise OSError("Insufficient space including 20 GiB working room")
    for target, part, info, n in sorted(missing, key=lambda item: item[-1]):
        name = info["rfilename"]
        print(f"Fetching {name} ({n / GIB:.3f} GiB)", flush=True)
        if n:
            if n + 20 * GIB > shutil.disk_usage(dest).free:
                raise OSError("Insufficient free space for next file")
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "120",
                    "--retry",
                    "4",
                    "--continue-at",
                    "-",
                    "-o",
                    str(part),
                    f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",
                ],
                check=True,
            )
        check(part, info)
        if target.exists() or target.is_symlink():
            raise ValueError("Target appeared during download")
        part.rename(target)
    label = "optional files" if args.extras else "core model" if args.core else "complete model"
    if args.suffix_only:
        label = "layer-39 worker files"
    print(f"Verified {label}: {dest}")


if __name__ == "__main__":
    main()
