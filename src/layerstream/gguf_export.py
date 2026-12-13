"""Experimental DeepSeek 4.1 LoRA transfer to an independently supplied GGUF base."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from .config import RunConfig
from .deepseek_eval import checked_adapter


def convert_tensors(tensors, rank):
    """Native x @ A @ B becomes GGML mul_mat(B, mul_mat(A, x))."""
    converted = {}
    for site, target, inputs, outputs in (
        ("wq_a", "attn_q_a", 5120, 1280),
        ("wo_b", "attn_output_b", 8192, 5120),
    ):
        for part, shape in (("a", (inputs, rank)), ("b", (rank, outputs))):
            key = f"blocks.39.attn.linears.{site}.lora_{part}"
            value = tensors.get(key)
            if (
                value is None
                or value.shape != shape
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Expected finite float32 {key} with shape {shape}")
            converted[f"blk.39.{target}.weight.lora_{part}"] = np.ascontiguousarray(value.T)
    if len(tensors) != len(converted):
        raise ValueError("Unexpected additional adapter tensors")
    return converted


def write_gguf(out, tensors, alpha):
    try:
        import gguf
    except ImportError as e:
        raise ValueError("Install gguf or use uv run --with gguf layerstream export-gguf") from e

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "adapter.gguf"
        w = gguf.GGUFWriter(path, "deepseek41")
        try:
            w.add_type("adapter")
            w.add_string("adapter.type", "lora")
            w.add_float32("adapter.lora.alpha", alpha)
            for name, value in tensors.items():
                w.add_tensor(name, value)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
        finally:
            w.close()
        reader = gguf.GGUFReader(path)
        restored = {t.name: t.data for t in reader.tensors}
        if restored.keys() != tensors.keys() or any(
            not np.array_equal(restored[k], v) for k, v in tensors.items()
        ):
            raise ValueError("GGUF adapter readback failed")
        os.link(path, out)  # Atomic publish without replacing an existing file.


def export(args):
    from safetensors.numpy import load_file

    run = Path(args.run_dir).expanduser().resolve()
    cfg = RunConfig.load(run / "run_config.json")
    root = Path(args.model_dir or cfg.model).expanduser().resolve()
    folder = run / "exported_adapters" / "deepseek"
    meta = checked_adapter(folder, root, cfg)
    pack = json.loads((root / "config.json").read_text())
    text = pack.get("text_config", {})
    if pack.get("model_type") != "deepseek_v41" or any(
        text.get(k) != v
        for k, v in dict(
            num_hidden_layers=40, hidden_size=5120, q_lora_rank=1280, o_groups=8, o_lora_rank=1024
        ).items()
    ):
        raise ValueError("Only the DeepSeek 4.1 Flash 1017 layer-39 layout is supported")
    alpha = float(meta["alpha"])
    if not math.isfinite(alpha) or alpha <= 0 or cfg.lora_rank < 1:
        raise ValueError("Invalid LoRA scaling")
    out = Path(args.output).expanduser().absolute()
    if out.suffix.lower() != ".gguf":
        raise ValueError("Choose an output ending in .gguf")
    tensors = convert_tensors(load_file(str(folder / "adapter.safetensors")), cfg.lora_rank)
    write_gguf(out, tensors, alpha)
    print(
        json.dumps(
            dict(
                adapter=str(out),
                source_sha256=meta["adapter_sha256"],
                architecture="deepseek41",
                base_gguf_verified=False,
                inference_verified=False,
            )
        )
    )
    return 0


def add_commands(sub):
    parser = sub.add_parser("export-gguf", help="Experimental DeepSeek 4.1 layer-39 adapter export")
    parser.add_argument("run_dir")
    parser.add_argument("--model-dir", help="Relocated identical source pack")
    parser.add_argument("--output", required=True, help="New LoRA GGUF file")
    parser.set_defaults(func=export)
