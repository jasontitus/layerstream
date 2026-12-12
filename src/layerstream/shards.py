"""Zero-duplication HuggingFace safetensors shard index, single-layer streamer, and prefix shard purger.

Combines AirLLM's layer-by-layer execution model with `mlx-stq-trainer`'s header-offset slicing
and `POSIX_FADV_DONTNEED` OS page-cache eviction—avoiding AirLLM's 2x disk duplication while
optionally purging frozen prefix shards (`0..K-1`) once boundary `K` activations are cached.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")

_RAW_DTYPE_MAP: dict[str, Any] = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,   # Raw IEEE BF16 16-bit pattern
    "F8_E4M3": np.uint8,
    "F8_E8M0": np.uint8,
    "I8": np.int8,
    "U8": np.uint8,
    "I16": np.int16,
    "U16": np.uint16,
    "I32": np.int32,
    "U32": np.uint32,
    "I64": np.int64,
    "BOOL": np.bool_,
}


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 bit patterns losslessly to float32."""
    u32 = np.asarray(u16, dtype=np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> raw uint16 BF16 bit patterns."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs without overflowing into sign flip
    nan_mask = np.isnan(f32)
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    if np.any(nan_mask):
        rounded = np.where(nan_mask, np.uint16(0x7FC0), rounded)
    return rounded


def advise_drop_page_cache(path: Path) -> None:
    """Advise the OS kernel to evict a shard's file pages from RAM (prevents cgroup page-cache OOM)."""
    fadv = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadv is None or dontneed is None or not path.is_file():
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            fadv(fd, 0, 0, dontneed)
        finally:
            os.close(fd)
    except OSError:
        pass


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read only the JSON header of a `.safetensors` file without touching tensor payload bytes."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        hlen = struct.unpack("<Q", raw_len)[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


def read_raw_tensor_slice(path: Path, name: str, header: dict[str, Any] | None = None, base_offset: int = 0) -> tuple[np.ndarray, str]:
    """Read a single tensor's exact byte range from a `.safetensors` shard."""
    if header is None:
        header, base_offset = read_safetensors_header(path)
    meta = header[name]
    dt_str = meta["dtype"]
    shape = tuple(int(x) for x in meta["shape"])
    off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    np_dt = _RAW_DTYPE_MAP.get(dt_str)
    if np_dt is None:
        raise ValueError(f"Unsupported safetensors dtype {dt_str!r} for tensor {name}")
    nbytes = off1 - off0
    itemsize = np.dtype(np_dt).itemsize
    count = nbytes // itemsize
    arr = np.fromfile(path, dtype=np_dt, count=count, offset=base_offset + off0)
    return arr.reshape(shape), dt_str


def tensor_layer_index(tensor_name: str) -> int | None:
    m = _LAYER_RE.search(tensor_name)
    return int(m.group(1)) if m else None


@dataclass
class ShardResolution:
    """Local model folder + weight map across 1 or N safetensors shards."""

    model_dir: Path
    config: dict[str, Any]
    weight_map: dict[str, str]  # tensor_name -> relative shard filename
    is_remote_cache: bool = False


class SafetensorsShardStreamer:
    """Zero-duplication layer-by-layer weight streamer over local or HuggingFace Hub checkpoints."""

    def __init__(
        self,
        model_path_or_id: str | Path,
        *,
        local_cache_dir: str | Path | None = None,
        evict_page_cache: bool = True,
    ):
        self.source = str(model_path_or_id)
        self.evict_page_cache = evict_page_cache
        self.local_cache_dir = Path(local_cache_dir).expanduser() if local_cache_dir else None
        self._header_cache: dict[Path, tuple[dict[str, Any], int]] = {}
        self.resolution = self._resolve()

    def _resolve(self) -> ShardResolution:
        p = Path(self.source).expanduser()
        if p.is_dir():
            cfg = json.loads((p / "config.json").read_text()) if (p / "config.json").is_file() else {}
            idx_file = p / "model.safetensors.index.json"
            if idx_file.is_file():
                idx = json.loads(idx_file.read_text())
                wmap = dict(idx["weight_map"])
            elif (p / "model.safetensors").is_file():
                hdr, _ = read_safetensors_header(p / "model.safetensors")
                wmap = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
            else:
                # Scan all *.safetensors in directory
                wmap = {}
                for sf in sorted(p.glob("*.safetensors")):
                    hdr, _ = read_safetensors_header(sf)
                    for k in hdr:
                        if k != "__metadata__":
                            wmap[k] = sf.name
            return ShardResolution(model_dir=p.resolve(), config=cfg, weight_map=wmap, is_remote_cache=False)

        # Remote HuggingFace Hub ID: download ONLY lightweight metadata files first!
        from huggingface_hub import hf_hub_download, list_repo_files

        repo_files = set(list_repo_files(self.source))
        target_dir = self.local_cache_dir
        dl_kwargs: dict[str, Any] = {"repo_id": self.source}
        if target_dir is not None:
            target_dir.mkdir(parents=True, exist_ok=True)
            dl_kwargs["local_dir"] = str(target_dir)

        meta_candidates = [
            f
            for f in repo_files
            if f in {
                "config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "tokenizer.model",
                "generation_config.json",
            }
        ]
        local_root: Path | None = target_dir
        for mf in sorted(meta_candidates):
            dl_path = Path(hf_hub_download(filename=mf, **dl_kwargs))
            if local_root is None:
                local_root = dl_path.parent

        assert local_root is not None
        cfg = json.loads((local_root / "config.json").read_text())
        if (local_root / "model.safetensors.index.json").is_file():
            idx = json.loads((local_root / "model.safetensors.index.json").read_text())
            wmap = dict(idx["weight_map"])
        elif "model.safetensors" in repo_files:
            # Single-shard model: fetch it when needed; list placeholder key
            sf_path = Path(hf_hub_download(filename="model.safetensors", **dl_kwargs))
            hdr, _ = read_safetensors_header(sf_path)
            wmap = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        else:
            raise FileNotFoundError(f"No safetensors weights found in HF repo {self.source!r}")

        return ShardResolution(
            model_dir=local_root.resolve(),
            config=cfg,
            weight_map=wmap,
            is_remote_cache=(target_dir is not None),
        )

    @property
    def model_dir(self) -> Path:
        return self.resolution.model_dir

    @property
    def config(self) -> dict[str, Any]:
        return self.resolution.config

    @property
    def weight_map(self) -> dict[str, str]:
        return self.resolution.weight_map

    def identity_sha256(self, boundary_layer: int) -> str:
        """Compute cryptographic identity binding over config, weight map, and boundary layer."""
        h = hashlib.sha256()
        h.update(json.dumps(self.config, sort_keys=True).encode())
        # Bind exact shard structure for prefix layers < boundary_layer
        prefix_map = {
            k: v
            for k, v in sorted(self.weight_map.items())
            if (tensor_layer_index(k) is None and ("embed" in k or "wte" in k))
            or (tensor_layer_index(k) is not None and tensor_layer_index(k) < boundary_layer)
        }
        h.update(json.dumps(prefix_map, sort_keys=True).encode())
        h.update(f":boundary={boundary_layer}".encode())
        return h.hexdigest()

    def ensure_shard(self, shard_filename: str) -> Path:
        """Ensure a specific `.safetensors` shard exists locally, downloading only that shard if remote."""
        shard_path = self.model_dir / shard_filename
        if shard_path.is_file():
            return shard_path
        from huggingface_hub import hf_hub_download

        dl_kwargs: dict[str, Any] = {"repo_id": self.source, "filename": shard_filename}
        if self.local_cache_dir is not None:
            dl_kwargs["local_dir"] = str(self.model_dir)
        return Path(hf_hub_download(**dl_kwargs))

    def _get_header(self, shard_path: Path) -> tuple[dict[str, Any], int]:
        cached = self._header_cache.get(shard_path)
        if cached is None:
            cached = read_safetensors_header(shard_path)
            self._header_cache[shard_path] = cached
        return cached

    def keys_for_layer(self, layer_idx: int) -> list[str]:
        return [k for k in self.weight_map if tensor_layer_index(k) == layer_idx]

    def keys_for_non_layer(self, kind: str) -> list[str]:
        """Return tensor names for `'embed'`, `'norm'`, or `'head'`."""
        out: list[str] = []
        for k in self.weight_map:
            if tensor_layer_index(k) is not None:
                continue
            low = k.lower()
            if kind == "embed" and ("embed_tokens" in low or "wte" in low or low.startswith("embed.")):
                out.append(k)
            elif kind == "norm" and ("norm" in low or "ln_f" in low) and "lm_head" not in low:
                out.append(k)
            elif kind == "head" and ("lm_head" in low or low.startswith("head.")):
                out.append(k)
        return out

    def load_tensors_f32(self, tensor_names: list[str]) -> dict[str, np.ndarray]:
        """Load ONLY the specified tensors from disk as float32 numpy arrays (decoding BF16/FP8/MXFP4)."""
        from .quants import dequantize_mxfp4_np

        by_shard: dict[str, list[str]] = {}
        for name in tensor_names:
            if name in self.weight_map:
                by_shard.setdefault(self.weight_map[name], []).append(name)

        raw_loaded: dict[str, tuple[np.ndarray, str]] = {}
        touched_shards: list[Path] = []
        for shard_name, names in by_shard.items():
            shard_path = self.ensure_shard(shard_name)
            touched_shards.append(shard_path)
            hdr, base_off = self._get_header(shard_path)
            for tname in names:
                raw_loaded[tname] = read_raw_tensor_slice(shard_path, tname, hdr, base_off)
                # Also grab companion `.scale` / `.scales` tensor if present in same shard
                scale_key = f"{tname[:-7]}.scale" if tname.endswith(".weight") else ""
                if scale_key and scale_key in hdr and scale_key not in raw_loaded:
                    raw_loaded[scale_key] = read_raw_tensor_slice(shard_path, scale_key, hdr, base_off)

        if self.evict_page_cache:
            for sp in touched_shards:
                advise_drop_page_cache(sp)

        out: dict[str, np.ndarray] = {}
        for tname in tensor_names:
            if tname not in raw_loaded:
                continue
            arr, dt = raw_loaded[tname]
            scale_key = f"{tname[:-7]}.scale" if tname.endswith(".weight") else ""
            if dt == "BF16":
                out[tname] = bf16_u16_to_f32(arr)
            elif dt == "F16":
                out[tname] = arr.astype(np.float32)
            elif dt in ("I8", "U8") and scale_key in raw_loaded and raw_loaded[scale_key][1] == "F8_E8M0":
                # Official OCP MXFP4 weight + E8M0 scale
                out[tname] = dequantize_mxfp4_np(arr.view(np.uint8), raw_loaded[scale_key][0].view(np.uint8))
            else:
                out[tname] = arr.astype(np.float32)
        return out

    def load_tensors_raw(self, tensor_names: list[str]) -> dict[str, tuple[np.ndarray, str]]:
        """Load exact raw numpy buffers + safetensors dtype tags without float32 expansion."""
        by_shard: dict[str, list[str]] = {}
        for name in tensor_names:
            if name in self.weight_map:
                by_shard.setdefault(self.weight_map[name], []).append(name)

        out: dict[str, tuple[np.ndarray, str]] = {}
        for shard_name, names in by_shard.items():
            shard_path = self.ensure_shard(shard_name)
            hdr, base_off = self._get_header(shard_path)
            for tname in names:
                out[tname] = read_raw_tensor_slice(shard_path, tname, hdr, base_off)
            if self.evict_page_cache:
                advise_drop_page_cache(shard_path)
        return out

    def exclusive_prefix_shards(self, boundary_layer: int, up_to_layer: int | None = None) -> list[Path]:
        """Identify shard files whose tensors ALL lie strictly inside the completed frozen prefix.

        When `up_to_layer` is provided (e.g., during layer-by-layer streaming on a laptop SSD),
        returns only shards whose highest layer index is `<= up_to_layer` and `< boundary_layer`,
        allowing each 4-8 GB frozen shard to be deleted immediately before downloading the next shard!
        """
        cfg = self.config.get("text_config", self.config)
        has_explicit_head = bool(self.keys_for_non_layer("head"))
        tied = bool(cfg.get("tie_word_embeddings", not has_explicit_head)) or (not has_explicit_head)
        ceiling = (boundary_layer - 1) if up_to_layer is None else min(up_to_layer, boundary_layer - 1)

        candidate_shards: set[str] = set()
        still_needed: set[str] = set()
        for tname, shard_name in self.weight_map.items():
            lidx = tensor_layer_index(tname)
            low = tname.lower()
            if lidx is not None:
                if lidx <= ceiling:
                    candidate_shards.add(shard_name)
                else:
                    still_needed.add(shard_name)
            else:
                is_embed = "embed_tokens" in low or "wte" in low or low.startswith("embed.")
                if is_embed and not tied:
                    candidate_shards.add(shard_name)
                else:
                    still_needed.add(shard_name)

        removable = sorted(candidate_shards - still_needed)
        return [self.model_dir / s for s in removable if (self.model_dir / s).is_file()]

    def purge_prefix_shards(self, boundary_layer: int, up_to_layer: int | None = None) -> dict[str, Any]:
        """Delete completed exclusive frozen prefix shard files (including HF cache backing blobs)."""
        purged_files: list[str] = []
        freed_bytes = 0
        for sp in self.exclusive_prefix_shards(boundary_layer, up_to_layer=up_to_layer):
            was_symlink = sp.is_symlink()
            real_target = sp.resolve() if was_symlink else sp
            size = real_target.stat().st_size if real_target.is_file() else sp.lstat().st_size
            self._header_cache.pop(sp, None)
            self._header_cache.pop(real_target, None)
            sp.unlink()
            if was_symlink and real_target.is_file() and "blobs" in real_target.parts:
                real_target.unlink()
            purged_files.append(sp.name)
            freed_bytes += size
        return {
            "purged_shards": purged_files,
            "freed_bytes": freed_bytes,
            "freed_gb": round(freed_bytes / (1024**3), 3),
        }
