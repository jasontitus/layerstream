"""Compose a local Qwen4 MLX pack using the original BF16 PLE table, without copying weights."""

import hashlib
import json
from pathlib import Path

from .models.ngram_shards import ShardedNgrams

INDEX = "model.safetensors.index.json"
MARKER = "layerstream_bf16.json"
NGRAM = ".ple.ple_embedding.ngram_embedding."


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(root):
    cfg = json.loads((root / "config.json").read_text())
    text = cfg.get("text_config", {})
    if (
        cfg.get("model_type") != "qwen4_moe"
        or text.get("num_hidden_layers") != 40
        or text.get("hidden_size") != 2048
        or text.get("ple_layer_ids") != [2]
        or text.get("split_ngram_parts") != 128
    ):
        raise ValueError("Expected Qwen4 35B A3B with one PLE table")
    for ref in (
        "ngram-table.safetensors",
        "ngram_table.bin",
        (cfg.get("ngram_table") or {}).get("file"),
        (cfg.get("mlx_lm_extra_tensors") or {}).get("ngram_file"),
    ):
        if ref and (root / ref).is_file():
            raise ValueError("Unexpected n-gram sidecar would override the BF16 table")
    weights = json.loads((root / INDEX).read_text())["weight_map"]
    for name in set(weights.values()):
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not name.endswith(".safetensors")
        ):
            raise ValueError("Expected simple local shard names")
        if not (root / name).is_file():
            raise ValueError(f"Missing weight shard {name}")
    return cfg, weights


def check_bf16(root):
    _, weights = _read(root)
    parts = {k: v for k, v in weights.items() if NGRAM in k}
    first = next((k for k in parts if k.endswith(".layers.1" + NGRAM + "shard_0.weight")), None)
    if not first or len(parts) != 128:
        raise ValueError(
            "Expected original BF16 Qwen4 n-grams. Use layerstream qwen-bf16 to attach them."
        )
    prefix = first.removesuffix("0.weight")
    table = ShardedNgrams(root, parts, prefix, 128, 160_003_584)
    if table.scale is not None or table.ends[-1] != 160_003_584:
        raise ValueError("Expected the complete 160,003,584-row BF16 n-gram table")
    return parts


def compose(model, source, out):
    model = model.expanduser().resolve(strict=True)
    source = source.expanduser().resolve(strict=True)
    cfg, weights = _read(model)
    quant = cfg.get("quantization", {})
    if cfg.get("expert_quant") or quant.get("mode") != "affine" or quant.get("bits") not in (4, 8):
        raise ValueError("Choose an MLX affine 4- or 8-bit Qwen4 pack")
    parts = check_bf16(source)
    if cfg["text_config"] != json.loads((source / "config.json").read_text())[
        "text_config"
    ] or digest(model / "tokenizer.json") != digest(source / "tokenizer.json"):
        raise ValueError("Qwen4 tokenizer or architecture mismatch")
    main = {k: v for k, v in weights.items() if NGRAM not in k}
    if set(main.values()) & set(parts.values()):
        raise ValueError("Conflicting weight filenames")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "vocab.json",
        "chat_template.jinja",
    ):
        if (model / name).is_file():
            (out / name).symlink_to(model / name)
    for root, mapping in ((model, main), (source, parts)):
        for name in set(mapping.values()):
            (out / name).symlink_to(root / name)
    (out / INDEX).write_text(
        json.dumps({"metadata": {}, "weight_map": {**main, **parts}}, indent=2)
    )
    (out / MARKER).write_text(json.dumps({"base": str(model), "bf16": str(source)}, indent=2))
    check_bf16(out)
    return out
