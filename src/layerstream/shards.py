"""Zero-duplication HuggingFace safetensors shard index, single-tensor streamer, and prefix shard purger.

Combines AirLLM's layer-by-layer execution model with `mlx-stq-trainer`'s header-offset slicing,
macOS `fcntl(F_NOCACHE)` + Linux `POSIX_FADV_DONTNEED` OS page-cache bypass, native IEEE `F8_E4M3` /
`MXFP4` / `STQ` / pre-quantized MLX `U32` decoding, and tensor-by-tensor streaming (eliminating
full-layer `float32` host RAM spikes).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import text_model_type

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")

_RAW_DTYPE_MAP: dict[str, Any] = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,   # Raw IEEE BF16 16-bit pattern (zero-copy viewable as bfloat16!)
    "F8_E4M3": np.uint8,
    "F8_E5M2": np.uint8,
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


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Build exact 256-entry OCP E4M3FN (`F8_E4M3`) -> float32 lookup table."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            val = sign * (2.0 ** -6) * (mant / 8.0)
        elif exp == 15 and mant == 7:
            val = float("nan")
        else:
            val = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
        lut[b] = val
    return lut


def _build_fp8_e5m2_lut() -> np.ndarray:
    """Build exact 256-entry IEEE-like E5M2 (`F8_E5M2`) -> float32 lookup table."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 2) & 0x1F
        mant = b & 0x03
        if exp == 0:
            val = sign * (2.0 ** -14) * (mant / 4.0)
        elif exp == 31:
            val = sign * float("inf") if mant == 0 else float("nan")
        else:
            val = sign * (2.0 ** (exp - 15)) * (1.0 + mant / 4.0)
        lut[b] = val
    return lut


_FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()
_FP8_E5M2_LUT = _build_fp8_e5m2_lut()

# Darwin XNU F_NOCACHE fcntl command (prevents Unified Buffer Cache fill during shard streaming)
_DARWIN_F_NOCACHE = 48


def decode_fp8_to_f32(raw_u8: np.ndarray, dt_str: str = "F8_E4M3", scale: np.ndarray | None = None) -> np.ndarray:
    """Decode `F8_E4M3` or `F8_E5M2` raw bytes to float32, applying scalar, channel, or block-128 scales."""
    lut = _FP8_E5M2_LUT if dt_str == "F8_E5M2" else _FP8_E4M3_LUT
    out = lut[raw_u8.view(np.uint8)]
    if scale is None:
        return out
    sc = np.asarray(scale, dtype=np.float32)
    if sc.ndim == 0 or sc.size == 1:
        return out * float(sc.reshape(-1)[0])
    if sc.shape == out.shape:
        return out * sc
    if out.ndim == 2 and sc.ndim == 2:
        # Block-wise FP8 scale (`[ceil(M/block_m), ceil(N/block_n)]`, e.g. 128x128 tiles on DeepSeek/Qwen4 FP8)
        m, n = out.shape
        bm = max(1, math.ceil(m / sc.shape[0]))
        bn = max(1, math.ceil(n / sc.shape[1]))
        sc_rep = np.repeat(np.repeat(sc, bm, axis=0)[:m, :], bn, axis=1)[:, :n]
        return out * sc_rep
    if out.ndim >= 2 and sc.ndim == 1:
        if sc.shape[0] == out.shape[0]:
            shape = [out.shape[0]] + [1] * (out.ndim - 1)
            return out * sc.reshape(shape)
        if sc.shape[0] == out.shape[-1]:
            return out * sc
    return out * sc


def _numpy_bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(u16, dtype=np.uint32) << 16
    return u32.view(np.float32)


def _numpy_f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    nan_mask = np.isnan(f32)
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    if np.any(nan_mask):
        rounded = np.where(nan_mask, np.uint16(0x7FC0), rounded)
    return rounded


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 bit patterns losslessly to float32."""
    from .cpu_accel import is_neon_codec_enabled, neon_bf16_u16_to_f32

    arr = np.asarray(u16, dtype=np.uint16)
    if arr.size >= 512 and is_neon_codec_enabled():
        return neon_bf16_u16_to_f32(arr)
    return _numpy_bf16_u16_to_f32(arr)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> raw uint16 BF16 bit patterns."""
    from .cpu_accel import is_neon_codec_enabled, neon_f32_to_bf16_u16

    f32 = np.asarray(arr, dtype=np.float32)
    if f32.size >= 512 and is_neon_codec_enabled():
        return neon_f32_to_bf16_u16(f32)
    return _numpy_f32_to_bf16_u16(f32)


def _apply_fd_nocache_on_darwin(fd: int) -> None:
    if sys.platform != "darwin":
        return
    try:
        import fcntl

        fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
    except Exception:
        pass


def advise_drop_page_cache(path: Path, offset: int = 0, length: int = 0) -> None:
    """Evict file pages from OS page cache (Linux `POSIX_FADV_DONTNEED` + macOS `F_NOCACHE`)."""
    if not path.is_file():
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            _apply_fd_nocache_on_darwin(fd)
            fadv = getattr(os, "posix_fadvise", None)
            dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
            if fadv is not None and dontneed is not None:
                fadv(fd, offset, length, dontneed)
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


def read_raw_tensor_slice(
    path: Path,
    name: str,
    header: dict[str, Any] | None = None,
    base_offset: int = 0,
    *,
    evict_page_cache: bool = False,
) -> tuple[np.ndarray, str]:
    """Read a single tensor's exact byte range from a `.safetensors` shard (bypassing macOS UBC when requested)."""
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
    file_off = base_offset + off0

    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    raw_buf: bytes | bytearray
    try:
        if evict_page_cache:
            _apply_fd_nocache_on_darwin(fd)
        has_pread = hasattr(os, "pread")
        if has_pread and nbytes > 0:
            first_chunk = os.pread(fd, nbytes, file_off)
            if not first_chunk:
                raise EOFError(f"Unexpected EOF reading tensor {name} from {path}")
            if len(first_chunk) == nbytes:
                raw_buf = first_chunk
            else:
                buf = bytearray(nbytes)
                mv = memoryview(buf)
                mv[: len(first_chunk)] = first_chunk
                read_so_far = len(first_chunk)
                while read_so_far < nbytes:
                    chunk = os.pread(fd, nbytes - read_so_far, file_off + read_so_far)
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading tensor {name} from {path}")
                    mv[read_so_far : read_so_far + len(chunk)] = chunk
                    read_so_far += len(chunk)
                raw_buf = buf
        else:
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            read_so_far = 0
            if not has_pread:
                os.lseek(fd, file_off, os.SEEK_SET)
            while read_so_far < nbytes:
                remaining = nbytes - read_so_far
                chunk = (
                    os.pread(fd, remaining, file_off + read_so_far)
                    if has_pread
                    else os.read(fd, min(remaining, 8 << 20))
                )
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading tensor {name} from {path}")
                mv[read_so_far : read_so_far + len(chunk)] = chunk
                read_so_far += len(chunk)
            raw_buf = buf
        if evict_page_cache:
            fadv = getattr(os, "posix_fadvise", None)
            dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
            if fadv is not None and dontneed is not None:
                fadv(fd, file_off, nbytes, dontneed)
    finally:
        os.close(fd)

    arr = np.frombuffer(raw_buf, dtype=np_dt).reshape(shape)
    return arr, dt_str


def tensor_layer_index(tensor_name: str) -> int | None:
    m = _LAYER_RE.search(tensor_name)
    return int(m.group(1)) if m else None


def _default_hf_hub_cache_root() -> Path:
    env_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return Path(env_cache).expanduser().resolve()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return (Path(hf_home).expanduser() / "hub").resolve()
    return (Path.home() / ".cache" / "huggingface" / "hub").resolve()


def _file_version(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _shard_sha256(path: Path, version: tuple[int, ...]) -> str:
    """Hash the complete file and reject changes during the read."""
    with path.open("rb") as f:
        _apply_fd_nocache_on_darwin(f.fileno())
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if _file_version(os.fstat(f.fileno())) != version or _file_version(path.stat()) != version:
            raise ValueError(f"Model shard changed while hashing: {path}")
    return digest


@lru_cache(maxsize=8192)
def _large_shard_sha256(path: Path, version: tuple[int, ...]) -> str:
    return _shard_sha256(path, version)


def _verify_shard(path: Path, expected: str | None, st: os.stat_result) -> str:
    hash_file = _shard_sha256 if st.st_size <= 16 * 1024 * 1024 else _large_shard_sha256
    digest = hash_file(path, _file_version(st))
    if expected is not None and digest != expected:
        raise ValueError(f"Model shard does not match pinned Hub SHA-256: {path}")
    return digest


def shard_digests(streamer, names: set[str]) -> dict[str, str]:
    """Unstaged Hub shards are identified by the pinned revision's LFS content hashes."""
    remote = getattr(streamer, "remote_digests", {})
    files = {}
    for name in names:
        path = streamer.model_dir / name
        try:
            st = path.stat()
        except FileNotFoundError:
            if name in remote:
                files[name] = remote[name]
        else:
            files[name] = _verify_shard(path, remote.get(name), st)
    return files


def prefix_identity_sha256(streamer, boundary_layer: int, files: dict[str, str] | None = None) -> str:
    prefix = {}
    for key, name in streamer.weight_map.items():
        layer = tensor_layer_index(key)
        if (layer is not None and layer < boundary_layer) or (
            layer is None and ("embed" in key.lower() or "wte" in key.lower())
        ):
            prefix[key] = name
    names = set(prefix.values())
    if files is None:
        files = shard_digests(streamer, names)
    if not names <= files.keys():
        raise ValueError("Missing prefix weights and no verified producer receipt")
    payload = [getattr(streamer, "config", {}), boundary_layer, prefix, {n: files[n] for n in names}]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass
class ShardResolution:
    """Local model folder + weight map across 1 or N safetensors shards."""

    model_dir: Path
    config: dict[str, Any]
    weight_map: dict[str, str]  # tensor_name -> relative shard filename
    is_remote_cache: bool = False


class SafetensorsShardStreamer:
    """Zero-duplication single-tensor weight streamer over local or HuggingFace Hub checkpoints."""

    def __init__(
        self,
        model_path_or_id: str | Path,
        *,
        local_cache_dir: str | Path | None = None,
        evict_page_cache: bool = True,
    ):
        self.source = str(model_path_or_id)
        self.evict_page_cache = evict_page_cache
        self.local_cache_dir = Path(local_cache_dir).expanduser().resolve() if local_cache_dir else None
        self._header_cache: dict[Path, tuple[dict[str, Any], int]] = {}
        self.remote_digests: dict[str, str] = {}
        self.revision: str | None = None
        self.resolution = self._resolve()
        self._qwen4 = text_model_type(self.config).startswith("qwen4")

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
                wmap = {}
                for sf in sorted(p.glob("*.safetensors")):
                    hdr, _ = read_safetensors_header(sf)
                    for k in hdr:
                        if k != "__metadata__":
                            wmap[k] = sf.name
            return ShardResolution(model_dir=p.resolve(), config=cfg, weight_map=wmap, is_remote_cache=False)

        # Remote HuggingFace Hub ID: download ONLY lightweight metadata files first!
        from huggingface_hub import hf_hub_download, model_info

        info = model_info(self.source, files_metadata=True)
        if not info.sha:
            raise ValueError("Cannot establish an immutable Hub revision")
        self.revision = info.sha
        repo_files = {item.rfilename: item for item in info.siblings}
        target_dir = self.local_cache_dir
        dl_kwargs: dict[str, Any] = {"repo_id": self.source, "revision": self.revision}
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
                "tokenizer-compat/tokenizer.json",
                "hf_quant_config.json",
                "merges.txt",
                "vocab.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "tokenizer.model",
                "generation_config.json",
                "stq_pack.json",
            }
        ]
        local_root: Path | None = target_dir
        for mf in sorted(meta_candidates):
            dl_path = Path(hf_hub_download(filename=mf, **dl_kwargs))
            if local_root is None:
                local_root = dl_path.parent

        assert local_root is not None
        cfg = json.loads((local_root / "config.json").read_text())
        if "model.safetensors.index.json" in repo_files:
            idx = json.loads((local_root / "model.safetensors.index.json").read_text())
            wmap = dict(idx["weight_map"])
        elif "model.safetensors" in repo_files:
            sf_candidate = Path(hf_hub_download(filename="model.safetensors", **dl_kwargs))
            hdr, _ = read_safetensors_header(sf_candidate)
            wmap = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        else:
            raise FileNotFoundError(f"No safetensors weights found in HF repo {self.source!r}")

        for name in set(wmap.values()):
            item = repo_files.get(name)
            digest = item.lfs.sha256 if item and item.lfs else None
            if not digest or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Missing immutable Hub SHA-256 for shard {name!r}")
            self.remote_digests[name] = digest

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

    def is_mlx_prequantized(self) -> tuple[bool, dict[str, Any]]:
        """Detect native MLX pre-quantized checkpoints (`U32` packed `.weight` + `.scales`)."""
        has_scales = any(k.endswith(".scales") for k in self.weight_map)
        q_cfg = self.config.get("quantization") or self.config.get("quantization_config") or {}
        if has_scales and isinstance(q_cfg, dict) and ("bits" in q_cfg or "group_size" in q_cfg):
            return True, {
                "bits": int(q_cfg.get("bits", 4)),
                "group_size": int(q_cfg.get("group_size", 64)),
                "mode": str(q_cfg.get("mode", "affine")),
            }
        return False, {}

    def identity_sha256(self, boundary_layer: int) -> str:
        return prefix_identity_sha256(self, boundary_layer)

    def legacy_identity_sha256(self, boundary_layer: int) -> str:
        """Historical metadata-only key for v1 validation receipts, never for cache reuse."""
        h = hashlib.sha256()
        h.update(json.dumps(self.config, sort_keys=True).encode())
        prefix_map = {
            k: v
            for k, v in sorted(self.weight_map.items())
            if (tensor_layer_index(k) is None and ("embed" in k or "wte" in k))
            or (tensor_layer_index(k) is not None and tensor_layer_index(k) < boundary_layer)
        }
        h.update(json.dumps(prefix_map, sort_keys=True).encode())
        h.update(f":boundary={boundary_layer}".encode())
        return h.hexdigest()

    def has_local_prefix_shards(self, boundary_layer: int) -> bool:
        """Return True if all shards needed for `layers 0 .. boundary_layer-1` exist locally."""
        needed: set[str] = set()
        for k, s in self.weight_map.items():
            lidx = tensor_layer_index(k)
            low = k.lower()
            if (lidx is not None and lidx < boundary_layer) or (
                lidx is None and ("embed_tokens" in low or "wte" in low or low.startswith("embed."))
            ):
                needed.add(s)
        return all((self.model_dir / s).is_file() for s in needed)

    def ensure_shard(self, shard_filename: str) -> Path:
        """Ensure a specific `.safetensors` shard exists locally, downloading only that shard if remote."""
        shard_path = self.model_dir / shard_filename
        try:
            st = shard_path.stat()
        except FileNotFoundError:
            if self.revision is None:
                raise FileNotFoundError(
                    f"Local shard {shard_filename!r} is missing from {self.model_dir} (was it purged via --purge-prefix-shards?)"
                ) from None
        else:
            if self.revision is not None:
                _verify_shard(shard_path, self.remote_digests[shard_filename], st)
            return shard_path
        from huggingface_hub import hf_hub_download

        dl_kwargs: dict[str, Any] = {"repo_id": self.source, "filename": shard_filename, "revision": self.revision}
        if self.local_cache_dir is not None:
            dl_kwargs["local_dir"] = str(self.model_dir)
        path = Path(hf_hub_download(**dl_kwargs))
        _verify_shard(path, self.remote_digests[shard_filename], path.stat())
        return path

    def _get_header(self, shard_path: Path) -> tuple[dict[str, Any], int]:
        cached = self._header_cache.get(shard_path)
        if cached is None:
            cached = read_safetensors_header(shard_path)
            self._header_cache[shard_path] = cached
        return cached

    def _text_key(self, key: str) -> bool:
        if self._qwen4:
            return key.startswith(("model.layers.", "model.embed_tokens.", "model.hyper_connection_mixer.",
                                   "model.language_model.", "language_model.model.", "language_model.lm_head.",
                                   "lm_head."))
        return True

    def keys_for_layer(self, layer_idx: int) -> list[str]:
        return [k for k in self.weight_map if tensor_layer_index(k) == layer_idx and self._text_key(k)]

    def keys_for_non_layer(self, kind: str) -> list[str]:
        """Return tensor names for `'embed'`, `'norm'`, or `'head'` (including HC / mixer modules)."""
        out: list[str] = []
        for k in self.weight_map:
            if tensor_layer_index(k) is not None or not self._text_key(k):
                continue
            low = k.lower()
            if kind == "embed" and ("embed_tokens" in low or "wte" in low or low.startswith("embed.")):
                out.append(k)
            elif kind == "norm" and (
                (("norm" in low or "ln_f" in low) and "lm_head" not in low)
                or "hc_head" in low
                or "hyper_connection_mixer" in low
                or "final_input" in low
            ):
                out.append(k)
            elif kind == "head" and ("lm_head" in low or low.startswith("head.")):
                out.append(k)
        return out

    def _is_companion_scale_key(self, tname: str) -> bool:
        if tname.endswith((".weight_scale_inv", "_scale_inv", ".weight_scale")):
            return True
        for suf in (".scale", ".suh", ".svh"):
            if tname.endswith(suf):
                stem_weight = f"{tname[: -len(suf)]}.weight"
                if stem_weight not in self.weight_map:
                    return False
                # Only treat `.scale` as a quantization companion if the paired `.weight` is actually quantized
                w_shard = self.ensure_shard(self.weight_map[stem_weight])
                hdr, _ = self._get_header(w_shard)
                w_dt = hdr.get(stem_weight, {}).get("dtype", "BF16")
                return w_dt in ("F8_E4M3", "F8_E5M2", "I8", "U8", "I32", "U32")
        return False

    def _load_single_raw(self, tname: str) -> tuple[np.ndarray, str]:
        shard_name = self.weight_map[tname]
        shard_path = self.ensure_shard(shard_name)
        hdr, base_off = self._get_header(shard_path)
        return read_raw_tensor_slice(
            shard_path, tname, hdr, base_off, evict_page_cache=self.evict_page_cache
        )

    def _find_companion_scale(self, tname: str) -> tuple[np.ndarray, str] | None:
        if not tname.endswith(".weight"):
            return None
        stem = tname[: -len(".weight")]
        candidates = (
            f"{tname}_scale_inv",
            f"{stem}.weight_scale_inv",
            f"{stem}.weight_scale",
            f"{stem}.scale",
            f"{stem}.scales",
        )
        for cand in candidates:
            if cand in self.weight_map:
                return self._load_single_raw(cand)
        return None

    def _decode_raw_to_f32(self, tname: str, arr: np.ndarray, dt: str) -> np.ndarray:
        """Decode a single raw tensor slice to float32 (supporting BF16, F16, FP8 E4M3/E5M2, MXFP4, STQ)."""
        from .quants import decode_hadamard_scaled, dequantize_mxfp4_np

        if dt == "F32":
            return arr
        if dt == "BF16":
            return bf16_u16_to_f32(arr)
        if dt == "F16":
            return arr.astype(np.float32)

        if dt in ("F8_E4M3", "F8_E5M2"):
            comp = self._find_companion_scale(tname)
            sc_f32: np.ndarray | None = None
            if comp is not None:
                sc_arr, sc_dt = comp
                if sc_dt == "BF16":
                    sc_f32 = bf16_u16_to_f32(sc_arr)
                elif sc_dt == "F8_E8M0":
                    sc_f32 = np.ldexp(np.ones_like(sc_arr, dtype=np.float32), sc_arr.astype(np.int32) - 127)
                else:
                    sc_f32 = sc_arr.astype(np.float32)
            return decode_fp8_to_f32(arr, dt_str=dt, scale=sc_f32)

        if dt in ("I8", "U8"):
            comp = self._find_companion_scale(tname)
            if comp is not None and comp[1] == "F8_E8M0":
                return dequantize_mxfp4_np(arr.view(np.uint8), comp[0].view(np.uint8))
            # Check STQ / EXL3 Hadamard pre/post diagonal scales (`.suh` / `.svh`)
            if tname.endswith(".weight"):
                stem = tname[: -len(".weight")]
                suh_k, svh_k = f"{stem}.suh", f"{stem}.svh"
                if suh_k in self.weight_map or svh_k in self.weight_map:
                    suh = self._decode_raw_to_f32(suh_k, *self._load_single_raw(suh_k)) if suh_k in self.weight_map else None
                    svh = self._decode_raw_to_f32(svh_k, *self._load_single_raw(svh_k)) if svh_k in self.weight_map else None
                    sc = self._decode_raw_to_f32(f"{stem}.scale", *comp) if comp is not None else 1.0
                    q_f = arr.astype(np.float32) * sc
                    return decode_hadamard_scaled(q_f, suh=suh, svh=svh)
            if comp is not None:
                sc_f32 = bf16_u16_to_f32(comp[0]) if comp[1] == "BF16" else comp[0].astype(np.float32)
                return decode_fp8_to_f32(arr, dt_str="F8_E4M3", scale=sc_f32)

        return arr.astype(np.float32)

    def iter_tensors_f32(self, tensor_names: list[str]) -> Iterator[tuple[str, np.ndarray]]:
        """Stream decoded float32 tensors ONE AT A TIME (preventing 55+ GB full-layer RAM spikes)."""
        for tname in tensor_names:
            if tname not in self.weight_map or self._is_companion_scale_key(tname):
                continue
            arr, dt = self._load_single_raw(tname)
            yield tname, self._decode_raw_to_f32(tname, arr, dt)

    def iter_tensors_bf16_u16(self, tensor_names: list[str]) -> Iterator[tuple[str, np.ndarray]]:
        """Stream compact 2-byte IEEE BF16 (`uint16` bit-pattern) tensors ONE AT A TIME (`0` float32 expansion on BF16!)."""
        for tname in tensor_names:
            if tname not in self.weight_map or self._is_companion_scale_key(tname):
                continue
            arr, dt = self._load_single_raw(tname)
            if dt == "BF16":
                yield tname, arr
            else:
                f32 = self._decode_raw_to_f32(tname, arr, dt)
                u16 = f32_to_bf16_u16(f32)
                del f32
                yield tname, u16

    def iter_tensors_raw(self, tensor_names: list[str]) -> Iterator[tuple[str, np.ndarray, str]]:
        """Stream raw `(name, np_array, dtype_str)` slices one tensor at a time (e.g. MLX `U32` pre-quantized)."""
        for tname in tensor_names:
            if tname not in self.weight_map:
                continue
            arr, dt = self._load_single_raw(tname)
            yield tname, arr, dt

    def load_tensors_f32(self, tensor_names: list[str]) -> dict[str, np.ndarray]:
        """Load the specified tensors as float32 numpy arrays (prefer `iter_tensors_*` for large layers)."""
        return dict(self.iter_tensors_f32(tensor_names))

    def load_tensors_raw(self, tensor_names: list[str]) -> dict[str, tuple[np.ndarray, str]]:
        """Load exact raw numpy buffers + safetensors dtype tags without float32 expansion."""
        return {tname: (arr, dt) for tname, arr, dt in self.iter_tensors_raw(tensor_names)}

    def _is_inside_global_hf_cache(self) -> bool:
        if self.local_cache_dir is not None:
            return False
        hub_root = _default_hf_hub_cache_root()
        try:
            return self.model_dir.resolve().is_relative_to(hub_root)
        except ValueError:
            return False

    def exclusive_prefix_names(self, boundary_layer: int, up_to_layer: int | None = None) -> set[str]:
        """Shards eligible for purge, even when only the producer receipt remains."""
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

        return candidate_shards - still_needed

    def exclusive_prefix_shards(self, boundary_layer: int, up_to_layer: int | None = None) -> list[Path]:
        removable = sorted(self.exclusive_prefix_names(boundary_layer, up_to_layer))
        return [self.model_dir / s for s in removable if (self.model_dir / s).is_file()]

    def purge_prefix_shards(
        self,
        boundary_layer: int,
        up_to_layer: int | None = None,
        *,
        allow_global_hf_cache: bool = False,
    ) -> dict[str, Any]:
        """Delete completed exclusive frozen prefix shard files inside isolated staging or local model directories.

        Refuses to mutate the user's shared global `~/.cache/huggingface/hub` unless `allow_global_hf_cache=True`.
        """
        if (self.model_dir / "layerstream_bf16.json").exists():
            raise PermissionError("Cannot purge linked BF16 model views")
        if not allow_global_hf_cache and self._is_inside_global_hf_cache():
            raise PermissionError(
                f"Refusing to delete shared global HuggingFace cache shards in {self.model_dir}. "
                f"Stage downloads via local_cache_dir when using --purge-prefix-shards."
            )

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
