"""Offline LoRA trunk-fold exporter for Sushi v1.11.0 `mistral5_lossless_v1` packs.

Decodes modified linear trunk/head/vision weights (`FAST6-G1`, `FAST8`, or `BF16`/`F32`/`F16`),
folds `delta_out_in = lora_scale * (lora_b.T @ lora_a.T)` in `float32`, re-encodes into the exact
original Sushi wire codec/dtype/shape, rewrites ONLY the touched shard(s) via chunked streaming
(zero multi-GB shard RAM spikes), copies `params.json` and `consolidated.safetensors.index.json`,
and symlinks all untouched shards (`consolidated-00003..00031.safetensors`, `tekken.json`).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .models.mistral5_codecs import (
    SAFETENSORS_RAW_DTYPE_MAP,
    Mistral5PackLoader,
    encode_fast6_g1,
    encode_fast8,
)
from .shards import bf16_u16_to_f32, f32_to_bf16_u16, read_safetensors_header

_COPY_CHUNK_BYTES = 8 << 20  # 8 MiB streaming copy buffer for untouched tensors


def _tensor_to_f32(val: Any) -> np.ndarray:
    if isinstance(val, mx.array):
        f32_mx = val.astype(mx.float32)
        mx.eval(f32_mx)
        return np.array(f32_mx, dtype=np.float32)
    arr = np.asarray(val)
    if arr.dtype == np.uint16:
        return bf16_u16_to_f32(arr)
    return np.asarray(arr, dtype=np.float32)


def _load_lora_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    if path.is_dir():
        for candidate in (
            "adapters.safetensors",
            "adapter.safetensors",
            "lora.safetensors",
            "adapter_model.safetensors",
        ):
            if (path / candidate).is_file():
                path = path / candidate
                break
        else:
            found = sorted(path.glob("*.safetensors"))
            if len(found) != 1:
                raise FileNotFoundError(
                    f"Expected a .safetensors file or single-file adapter dir at {path}"
                )
            path = found[0]
    if not path.is_file():
        raise FileNotFoundError(f"LoRA weights file not found: {path}")

    hdr, base_off = read_safetensors_header(path)
    out: dict[str, np.ndarray] = {}
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        for key, meta in hdr.items():
            if key == "__metadata__":
                continue
            dt_str = str(meta["dtype"])
            np_dt = SAFETENSORS_RAW_DTYPE_MAP.get(dt_str)
            if np_dt is None:
                raise ValueError(f"Unsupported LoRA safetensors dtype {dt_str!r} for {key!r}")
            shape = tuple(int(x) for x in meta["shape"])
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nbytes = off1 - off0
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            pos = 0
            if not hasattr(os, "pread"):
                os.lseek(fd, base_off + off0, os.SEEK_SET)
            while pos < nbytes:
                rem = nbytes - pos
                chunk = (
                    os.pread(fd, rem, base_off + off0 + pos)
                    if hasattr(os, "pread")
                    else os.read(fd, min(rem, _COPY_CHUNK_BYTES))
                )
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading {key!r} from {path}")
                mv[pos : pos + len(chunk)] = chunk
                pos += len(chunk)
            raw = np.frombuffer(buf, dtype=np_dt).reshape(shape)
            out[key] = bf16_u16_to_f32(raw) if dt_str == "BF16" else raw.astype(np.float32)
    finally:
        os.close(fd)
    return out


def _build_hf_to_sushi_prefix_map(loader: Mistral5PackLoader) -> dict[str, str]:
    """Build reverse alias lookup so HF/MLX-named LoRA prefixes also resolve cleanly to Sushi stems."""
    pattern = str(loader.params.get("hybrid_layer_pattern") or "")
    sublayer_to_block: list[int] = []
    block_idx = -1
    for ch in pattern:
        if ch in ("M", "*"):
            block_idx += 1
        sublayer_to_block.append(max(0, block_idx))

    aliases: dict[str, str] = {
        "model.embed_tokens": "tok_embeddings",
        "language_model.model.embed_tokens": "tok_embeddings",
        "embed_tokens": "tok_embeddings",
        "lm_head": "output",
        "language_model.lm_head": "output",
    }
    renames = (
        ("attention.wo", "self_attn.o_proj"),
        ("attention.", "self_attn."),
        ("ffn.ffn.", "mlp."),
        ("feed_forward.", "mlp."),
        ("routed_expert_", "mlp.routed_expert_"),
        ("shared_experts.", "mlp.shared_experts."),
        ("gate", "mlp.gate"),
    )

    for key in loader.weight_map:
        if not key.endswith(".weight"):
            continue
        stem = key[: -len(".weight")]
        aliases[stem] = stem
        aliases[f"model.{stem}"] = stem
        aliases[f"language_model.{stem}"] = stem
        aliases[f"language_model.model.{stem}"] = stem

        if stem.startswith("layers.") and sublayer_to_block:
            parts = stem.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                sub_i = int(parts[1])
                rest = parts[2]
                if sub_i < len(sublayer_to_block):
                    blk_i = sublayer_to_block[sub_i]
                    mapped_rest = rest
                    for src_pfx, dst_pfx in renames:
                        if rest == src_pfx or rest.startswith(src_pfx):
                            mapped_rest = dst_pfx + rest[len(src_pfx) :]
                            break
                    for root in ("model.layers", "language_model.model.layers", "layers"):
                        cand = f"{root}.{blk_i}.{mapped_rest}"
                        aliases.setdefault(cand, stem)
    return aliases


def _extract_lora_deltas(
    raw_lora: Mapping[str, Any],
    loader: Mistral5PackLoader,
    lora_scale: float,
) -> dict[str, np.ndarray]:
    """Pair `{prefix}.lora_a` / `{prefix}.lora_b` and compute `[out_features, in_features]` float32 deltas."""
    lora_a_map: dict[str, tuple[np.ndarray, bool]] = {}
    lora_b_map: dict[str, tuple[np.ndarray, bool]] = {}

    for key, val in raw_lora.items():
        arr = _tensor_to_f32(val)
        if arr.ndim != 2:
            raise ValueError(f"LoRA factor {key!r} must be 2D, got shape={arr.shape}")
        if key.endswith(".lora_a"):
            lora_a_map[key[: -len(".lora_a")]] = (arr, False)
        elif key.endswith(".lora_b"):
            lora_b_map[key[: -len(".lora_b")]] = (arr, False)
        elif key.endswith(".lora_A.weight"):
            lora_a_map[key[: -len(".lora_A.weight")]] = (arr, True)
        elif key.endswith(".lora_B.weight"):
            lora_b_map[key[: -len(".lora_B.weight")]] = (arr, True)
        else:
            raise ValueError(
                f"Unrecognized LoRA parameter key {key!r}; expected '{{prefix}}.lora_a' / '{{prefix}}.lora_b'"
            )

    if set(lora_a_map.keys()) != set(lora_b_map.keys()):
        missing_b = sorted(set(lora_a_map.keys()) - set(lora_b_map.keys()))
        missing_a = sorted(set(lora_b_map.keys()) - set(lora_a_map.keys()))
        raise ValueError(f"Unpaired LoRA factors: missing lora_b={missing_b}, missing lora_a={missing_a}")

    alias_map: dict[str, str] | None = None
    deltas: dict[str, np.ndarray] = {}
    scale_f32 = np.float32(lora_scale)

    for raw_prefix in sorted(lora_a_map.keys()):
        a_arr, a_peft = lora_a_map[raw_prefix]
        b_arr, b_peft = lora_b_map[raw_prefix]
        if a_peft != b_peft:
            raise ValueError(f"Mixed MLX/PEFT LoRA conventions for prefix {raw_prefix!r}")

        if not a_peft:
            # MLX convention: lora_a is [in_features, rank], lora_b is [rank, out_features]
            if a_arr.shape[1] != b_arr.shape[0]:
                raise ValueError(
                    f"LoRA rank mismatch for {raw_prefix!r}: lora_a={a_arr.shape}, lora_b={b_arr.shape}"
                )
            delta = (b_arr.T @ a_arr.T).astype(np.float32) * scale_f32
        else:
            # PEFT convention: lora_A.weight is [rank, in_features], lora_B.weight is [out_features, rank]
            if a_arr.shape[0] != b_arr.shape[1]:
                raise ValueError(
                    f"PEFT LoRA rank mismatch for {raw_prefix!r}: lora_A={a_arr.shape}, lora_B={b_arr.shape}"
                )
            delta = (b_arr @ a_arr).astype(np.float32) * scale_f32

        cand_prefix = raw_prefix[: -len(".weight")] if raw_prefix.endswith(".weight") else raw_prefix
        if cand_prefix.startswith("base_model.model."):
            cand_prefix = cand_prefix[len("base_model.model.") :]
        if cand_prefix.startswith("model.layers."):
            cand_prefix = "layers." + cand_prefix[len("model.layers.") :]
        if cand_prefix.startswith("blocks."):
            cand_prefix = "layers." + cand_prefix[len("blocks.") :]
        if loader.has_tensor(f"{cand_prefix}.weight"):
            sushi_prefix = cand_prefix
        else:
            if alias_map is None:
                alias_map = _build_hf_to_sushi_prefix_map(loader)
            if cand_prefix not in alias_map:
                raise KeyError(
                    f"LoRA prefix {raw_prefix!r} does not match any linear weight in {loader.model_dir}"
                )
            sushi_prefix = alias_map[cand_prefix]

        if sushi_prefix in deltas:
            deltas[sushi_prefix] = deltas[sushi_prefix] + delta
        else:
            deltas[sushi_prefix] = np.ascontiguousarray(delta, dtype=np.float32)

    return deltas


def _encode_folded_prefix(
    loader: Mistral5PackLoader,
    prefix: str,
    delta_out_in: np.ndarray,
) -> tuple[str, dict[str, tuple[str, list[int], bytes]]]:
    """Decode `{prefix}` directly in `float32`, add `delta_out_in`, and re-encode into exact wire tensors."""
    codec = loader.detect_linear_codec(prefix)
    base_f32 = loader.load_linear_f32(prefix)

    if base_f32.shape != delta_out_in.shape:
        raise ValueError(
            f"LoRA delta shape {delta_out_in.shape} does not match decoded {prefix!r} shape {base_f32.shape}"
        )

    folded_f32 = base_f32 + delta_out_in.astype(np.float32)
    w_key = f"{prefix}.weight"
    s_key = f"{prefix}.scales"
    _, orig_w_meta, _ = loader.tensor_meta(w_key)
    orig_w_dtype = str(orig_w_meta["dtype"])
    orig_w_shape = [int(x) for x in orig_w_meta["shape"]]

    encoded: dict[str, tuple[str, list[int], bytes]] = {}
    if codec == "fast6_g1":
        _, orig_s_meta, _ = loader.tensor_meta(s_key)
        orig_s_arr, _ = loader.load_raw_numpy(s_key)
        w_i32, s_f32 = encode_fast6_g1(folded_f32, orig_scales=orig_s_arr)
        if list(w_i32.shape) != orig_w_shape or orig_w_dtype != "I32":
            raise ValueError(
                f"FAST6-G1 re-encode shape/dtype mismatch for {w_key}: {(w_i32.shape, 'I32')} vs {(orig_w_shape, orig_w_dtype)}"
            )
        orig_s_shape = [int(x) for x in orig_s_meta["shape"]]
        s_reshaped = s_f32.reshape(orig_s_shape)
        encoded[w_key] = ("I32", orig_w_shape, np.ascontiguousarray(w_i32, dtype="<i4").tobytes())
        encoded[s_key] = (
            str(orig_s_meta["dtype"]),
            orig_s_shape,
            np.ascontiguousarray(s_reshaped, dtype="<f4").tobytes(),
        )
    elif codec == "fast8":
        _, orig_s_meta, _ = loader.tensor_meta(s_key)
        w_i8, s_f16 = encode_fast8(folded_f32)
        if list(w_i8.shape) != orig_w_shape or orig_w_dtype != "I8":
            raise ValueError(
                f"FAST8 re-encode shape/dtype mismatch for {w_key}: {(w_i8.shape, 'I8')} vs {(orig_w_shape, orig_w_dtype)}"
            )
        orig_s_shape = [int(x) for x in orig_s_meta["shape"]]
        s_reshaped = s_f16.reshape(orig_s_shape)
        encoded[w_key] = ("I8", orig_w_shape, np.ascontiguousarray(w_i8, dtype=np.int8).tobytes())
        encoded[s_key] = (
            str(orig_s_meta["dtype"]),
            orig_s_shape,
            np.ascontiguousarray(s_reshaped, dtype="<f2").tobytes(),
        )
    elif codec == "bf16":
        w_u16 = f32_to_bf16_u16(folded_f32)
        encoded[w_key] = ("BF16", orig_w_shape, np.ascontiguousarray(w_u16, dtype="<u2").tobytes())
    elif codec == "f32":
        encoded[w_key] = ("F32", orig_w_shape, np.ascontiguousarray(folded_f32, dtype="<f4").tobytes())
    elif codec == "f16":
        encoded[w_key] = ("F16", orig_w_shape, np.ascontiguousarray(folded_f32, dtype="<f2").tobytes())
    else:
        raise ValueError(f"Unsupported codec {codec!r} for {prefix!r}")

    return codec, encoded


def _rewrite_modified_shard_streaming(
    base_shard_path: Path,
    out_shard_path: Path,
    loader: Mistral5PackLoader,
    prefixes_in_shard: list[str],
    deltas: dict[str, np.ndarray],
    folded_codecs_out: dict[str, str],
    cross_shard_stash: dict[str, tuple[str, list[int], bytes]],
) -> None:
    """Stream-rewrite a modified shard without loading untouched tensors into memory."""
    base_hdr, base_data_start = read_safetensors_header(base_shard_path)

    tensor_keys = [k for k in base_hdr if k != "__metadata__"]
    tensor_keys.sort(key=lambda k: int(base_hdr[k]["data_offsets"][0]))

    # Build output header upfront (every Sushi codec preserves exact shape, dtype, and byte length).
    out_hdr: dict[str, Any] = {}
    if "__metadata__" in base_hdr:
        out_hdr["__metadata__"] = base_hdr["__metadata__"]

    cursor = 0
    for key in tensor_keys:
        meta = base_hdr[key]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = off1 - off0
        out_hdr[key] = {
            "dtype": meta["dtype"],
            "shape": list(meta["shape"]),
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes

    hdr_json = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with ASCII spaces so (8 + len(hdr_json)) is 64-byte aligned (and len(hdr_json) % 8 == 0).
    pad_len = (64 - ((8 + len(hdr_json)) % 64)) % 64
    hdr_padded = hdr_json + (b" " * pad_len)

    # Map tensor key -> prefix for lazy on-demand encoding as we stream through the shard.
    key_to_prefix: dict[str, str] = {}
    for pfx in prefixes_in_shard:
        key_to_prefix[f"{pfx}.weight"] = pfx
        if loader.has_tensor(f"{pfx}.scales"):
            key_to_prefix[f"{pfx}.scales"] = pfx

    local_encoded_cache: dict[str, tuple[str, list[int], bytes]] = {}
    tmp_path = out_shard_path.with_name(f"{out_shard_path.name}.tmp")

    src_fd = os.open(base_shard_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(struct.pack("<Q", len(hdr_padded)))
            out_f.write(hdr_padded)

            for key in tensor_keys:
                meta = base_hdr[key]
                off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                expected_nbytes = off1 - off0

                if key in cross_shard_stash:
                    _, _, raw_bytes = cross_shard_stash.pop(key)
                    if len(raw_bytes) != expected_nbytes:
                        raise ValueError(f"Encoded byte size mismatch for {key}: {len(raw_bytes)} != {expected_nbytes}")
                    out_f.write(raw_bytes)
                    continue

                if key in key_to_prefix:
                    pfx = key_to_prefix[key]
                    if key not in local_encoded_cache:
                        codec, enc_map = _encode_folded_prefix(loader, pfx, deltas[pfx])
                        folded_codecs_out[pfx] = codec
                        for ek, eval_tuple in enc_map.items():
                            if ek in base_hdr:
                                local_encoded_cache[ek] = eval_tuple
                            else:
                                cross_shard_stash[ek] = eval_tuple
                    _, _, raw_bytes = local_encoded_cache.pop(key)
                    if len(raw_bytes) != expected_nbytes:
                        raise ValueError(f"Encoded byte size mismatch for {key}: {len(raw_bytes)} != {expected_nbytes}")
                    out_f.write(raw_bytes)
                    continue

                # Untouched tensor: stream raw bytes directly from base_shard_path in 8 MiB chunks.
                src_pos = base_data_start + off0
                remaining = expected_nbytes
                if not hasattr(os, "pread"):
                    os.lseek(src_fd, src_pos, os.SEEK_SET)
                while remaining > 0:
                    step = min(remaining, _COPY_CHUNK_BYTES)
                    chunk = (
                        os.pread(src_fd, step, src_pos)
                        if hasattr(os, "pread")
                        else os.read(src_fd, step)
                    )
                    if not chunk:
                        raise EOFError(f"Unexpected EOF copying untouched tensor {key!r} from {base_shard_path}")
                    out_f.write(chunk)
                    src_pos += len(chunk)
                    remaining -= len(chunk)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        os.close(src_fd)

    tmp_path.replace(out_shard_path)


def _replace_with_symlink(target: Path, link_path: Path) -> None:
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    os.symlink(target, link_path)


def fold_lora_into_sushi_pack(
    base_pack_dir: str | Path,
    lora_weights: dict[str, np.ndarray] | str | Path,
    out_pack_dir: str | Path,
    *,
    lora_scale: float = 1.0,
) -> dict[str, Any]:
    """Fold offline LoRA adapters into a Sushi v1.11.0 `mistral5_lossless_v1` checkpoint directory.

    Rewrites ONLY modified safetensors shard(s), copies `params.json` and
    `consolidated.safetensors.index.json`, and symlinks all untouched shards plus `tekken.json`.
    """
    base_dir = Path(base_pack_dir).expanduser().resolve()
    out_dir = Path(out_pack_dir).expanduser().resolve()
    if base_dir == out_dir:
        raise ValueError(f"out_pack_dir must differ from base_pack_dir ({base_dir})")

    loader = Mistral5PackLoader(base_dir)
    if isinstance(lora_weights, (str, Path)):
        raw_lora: Mapping[str, Any] = _load_lora_safetensors_f32(Path(lora_weights).expanduser())
    elif isinstance(lora_weights, Mapping):
        raw_lora = lora_weights
    else:
        raise TypeError(f"Unsupported lora_weights type {type(lora_weights).__name__}")

    deltas = _extract_lora_deltas(raw_lora, loader, float(lora_scale))

    # Group folded prefixes by target shard(s).
    shard_to_prefixes: dict[str, list[str]] = {}
    for pfx in sorted(deltas.keys()):
        w_shard = loader.weight_map[f"{pfx}.weight"]
        shard_to_prefixes.setdefault(w_shard, []).append(pfx)
        s_key = f"{pfx}.scales"
        if loader.has_tensor(s_key):
            s_shard = loader.weight_map[s_key]
            if s_shard != w_shard:
                shard_to_prefixes.setdefault(s_shard, [])

    all_shards = sorted(
        set(loader.weight_map.values())
        | {p.name for p in base_dir.glob("*.safetensors")}
    )
    modified_shards = sorted(shard_to_prefixes.keys())
    untouched_shards = [s for s in all_shards if s not in shard_to_prefixes]

    out_dir.mkdir(parents=True, exist_ok=True)
    needed_bytes = sum(
        (base_dir / s).stat().st_size
        for s in modified_shards
        if (base_dir / s).is_file() and not (out_dir / s).is_file()
    )
    free_bytes = shutil.disk_usage(out_dir).free
    if needed_bytes > 0 and free_bytes < needed_bytes + (256 << 20):
        raise OSError(
            f"Insufficient free disk space in {out_dir} to rewrite {len(modified_shards)} shard(s): "
            f"need {(needed_bytes + (256 << 20)) / (1 << 30):.2f} GiB, have {free_bytes / (1 << 30):.2f} GiB"
        )

    # Copy params.json and consolidated.safetensors.index.json into out_pack_dir.
    for meta_name in ("params.json", "consolidated.safetensors.index.json"):
        src_meta = base_dir / meta_name
        if src_meta.is_file():
            dst_meta = out_dir / meta_name
            if dst_meta.is_symlink():
                dst_meta.unlink()
            shutil.copy2(src_meta, dst_meta)

    # Symlink tekken.json if present in base_pack_dir.
    tekken_src = base_dir / "tekken.json"
    if tekken_src.exists() or tekken_src.is_symlink():
        _replace_with_symlink(tekken_src.resolve(), out_dir / "tekken.json")

    # Symlink all untouched safetensors shards.
    for shard_name in untouched_shards:
        src_shard = base_dir / shard_name
        target = src_shard.resolve() if src_shard.exists() else src_shard
        _replace_with_symlink(target, out_dir / shard_name)

    # Stream-rewrite only the modified safetensors shards.
    folded_codecs: dict[str, str] = {}
    cross_shard_stash: dict[str, tuple[str, list[int], bytes]] = {}
    for shard_name in modified_shards:
        dst_shard = out_dir / shard_name
        if dst_shard.is_symlink():
            dst_shard.unlink()
        _rewrite_modified_shard_streaming(
            base_dir / shard_name,
            dst_shard,
            loader,
            shard_to_prefixes[shard_name],
            deltas,
            folded_codecs,
            cross_shard_stash,
        )

    if cross_shard_stash:
        raise RuntimeError(f"Unflushed cross-shard companion tensors: {sorted(cross_shard_stash.keys())}")

    return {
        "base_pack_dir": str(base_dir),
        "out_pack_dir": str(out_dir),
        "lora_scale": float(lora_scale),
        "folded_prefixes": sorted(deltas.keys()),
        "folded_codecs": folded_codecs,
        "modified_shards": modified_shards,
        "symlinked_shards": untouched_shards,
        "num_folded_tensors": len(deltas),
    }


__all__ = ["fold_lora_into_sushi_pack"]
