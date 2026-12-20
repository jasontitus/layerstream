"""Offline planning. Inspect metadata without importing a GPU runtime or downloading weights."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .config import (
    VALID_BACKENDS,
    VALID_CACHE_DTYPES,
    VALID_OBJECTIVES,
    VALID_QUANTS,
    ModelSpec,
    resolve_model_spec,
    supports_direct_answers,
)
from .hardware import HardwareProfile, detect_hardware, plan_training_fit


def _check_header(path: Path, expected: set[str]) -> None:
    # Sushi packs can include alignment gaps, so use the streamer's offset convention.
    size = path.stat().st_size
    with path.open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        if not 2 <= n <= min(size - 8, 100_000_000):
            raise ValueError("invalid header size")
        header = json.loads(stream.read(n))
    header.pop("__metadata__", None)
    if not header or not expected.issubset(header):
        raise ValueError("missing indexed tensor")
    for item in header.values():
        first, last = item["data_offsets"]
        if not 0 <= first <= last <= size - 8 - n:
            raise ValueError("truncated tensor payload")


def _files(
    root,
    deep,
    require_cache,
    check_files,
    issues,
    cautions,
    *,
    boundary,
    publisher=False,
    ink_boundary=None,
    mistral5=False,
):
    tokenizer = root / "tokenizer.json"
    tekken = root / "tekken.json"
    if mistral5 and tekken.is_file():
        if check_files:
            from .mistral5_tekken import TekkenV15Tokenizer

            try:
                tok_m5 = TekkenV15Tokenizer.from_file(tekken)
                if not tok_m5.encode("test"):
                    issues.append("Tekken tokenizer produced no tokens for a test string.")
            except Exception:
                issues.append("Cannot parse or use tekken.json.")
    else:
        if not tokenizer.is_file() and not deep:
            tokenizer = root / "tokenizer-compat/tokenizer.json"
        if tokenizer.is_file():
            if check_files:
                from tokenizers import Tokenizer

                from .data import prepare_hf_tokenizer

                try:
                    tok = Tokenizer.from_file(str(tokenizer))
                    runner = prepare_hf_tokenizer(tok)
                    if not runner.encode("test", add_special_tokens=False).ids:
                        issues.append("Tokenizer produced no tokens for a test string.")
                except Exception:
                    issues.append("Cannot parse or use tokenizer.json.")
        elif not deep and any(
            (root / f).is_file()
            for f in ("tokenizer.model", "vocab.json", "spiece.model", "tiktoken.model")
        ):
            cautions.append("Confirm the Transformers tokenizer loads correctly before training.")
        else:
            wanted = "tekken.json or tokenizer.json" if mistral5 else "tokenizer.json"
            issues.append(
                f"Supply the checkpoint's {wanted} to avoid byte fallback or a failed load."
            )

    index = root / "model.safetensors.index.json"
    if mistral5 and not index.is_file() and (root / "consolidated.safetensors.index.json").is_file():
        index = root / "consolidated.safetensors.index.json"
    files = defaultdict(set)
    if index.is_file():
        mapping = json.loads(index.read_text()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            issues.append("Invalid or empty weight_map in model.safetensors.index.json.")
            return
        for key, name in mapping.items():
            if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
                issues.append("The weight index contains an invalid relative shard path.")
                return
            files[name].add(key)
    elif deep:
        issues.append("DeepSeek requires model.safetensors.index.json.")
    elif (root / "model.safetensors").is_file():
        files["model.safetensors"] = set()
    else:
        for f in root.glob("*.safetensors"):
            files[f.name] = set()

    required = set(files)
    if ink_boundary and index.is_file():
        if "model.llm.embed.weight" in mapping:
            required.add("hf_quant_config.json")
            if f"model.llm.layers.{ink_boundary}.attn.wq_du.weight" not in mapping:
                issues.append(f"Missing Inkling 2 layer-{ink_boundary} attention tensors.")
            if ink_boundary == 18 and "model.llm.middle_cycle_cross_pass_queries" not in mapping:
                issues.append("Missing Inkling 2 Mini cross-pass queries.")
        elif "language_model.model.embed_tokens.weight" not in mapping:
            issues.append("Expected publisher Inkling 2 or native MLX-VLM weights.")
    if deep and publisher and index.is_file():
        required.add("tokenizer_config.json")
        if not {"layers.39.attn.wq_a.weight", "layers.39.ffn.experts.0.w1.scale"}.issubset(mapping):
            issues.append("Expected publisher layer-39 FP8 attention and FP4 experts.")
    if deep and not publisher:
        from .deepseek_eval import _pack_file

        # DeepSeek ignores non-training tensors such as optional prediction heads.
        required = {"model-globals.safetensors", "tokenizer_config.json"}
        for layer in range(39 if require_cache else 0, 40):
            for kind in ("layer", "trunk"):
                required.add(_pack_file(root, kind, layer).name)
        if not require_cache:
            banks = {f"engram-model-000{i}-of-00048.safetensors" for i in (47, 48)}
            if (root / "engram/engram-manifest.json").is_file() and not all(
                (root / f).is_file() for f in banks
            ):
                required.update(
                    {
                        "engram/engram-manifest.json",
                        "engram/engram-L1.bin",
                        "engram/engram-L14.bin",
                        "engram-token-map.u32",
                        "engram-token-map.u32.json",
                    }
                )
            else:
                required.update(banks)
    if not required:
        issues.append("No local safetensors weights were found.")
        return
    missing = sorted(f for f in required if not (root / f).is_file())
    if missing:
        note = f"Missing {len(missing)} file(s), including {missing[0]}."
        if require_cache and not deep and len(missing) < len(required):
            from .shards import tensor_layer_index

            # A warm cache replaces prefix layers, never the trained suffix or readout.
            for name in missing:
                if not files[name] or any(
                    (layer := tensor_layer_index(key)) is not None
                    and layer >= boundary
                    or key.startswith(("lm_head.", "model.norm.", "model.llm.attn_res.", "output.", "norm."))
                    for key in files[name]
                ):
                    issues.append(f"Cached training still requires {name}.")
                    break
            else:
                cautions.append(note + " Verify that only cached prefix shards are absent.")
        else:
            issues.append(note)
    if check_files:
        for name in sorted(required.difference(missing)):
            if name.endswith(".safetensors"):
                try:
                    _check_header(root / name, files[name])
                except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
                    issues.append(
                        f"Invalid shard header, missing tensor or truncated data in {name}."
                    )
                    return


def preflight(
    model: str | ModelSpec,
    *,
    hardware: HardwareProfile | None = None,
    backend: str = "auto",
    require_cache: bool = False,
    remote: bool = False,
    check_files: bool = False,
    **options: Any,
) -> dict:
    """Return the flat FitPlan plus independent compatibility and layer choices.

    Status describes a known training route, never a claim of numerical parity.
    Budget estimates are advisory and independent of loader or package errors.
    """
    spec = resolve_model_spec(model) if isinstance(model, str) else model
    hw = hardware or detect_hardware()
    root = Path(spec.model_id).expanduser()
    kind = spec.model_type
    m5 = kind == "mistral5"
    has_config = (root / "config.json").is_file()
    has_m5_params = m5 and (root / "params.json").is_file()
    local = has_config or has_m5_params
    deep = kind.startswith("deepseek_v41")
    ink = kind.startswith("inkling2")
    ink_small = kind in ("inkling2", "inkling2_text")
    deep_fp4 = deep and spec.native_quant == "mxfp4" and spec.min_safe_boundary == 39
    qwen = kind in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text")
    objective = options.get("objective", "sft")
    if backend not in VALID_BACKENDS or objective not in VALID_OBJECTIVES:
        raise ValueError("Unknown training backend or objective")
    if (
        options.get("quant_mode", "auto") not in VALID_QUANTS
        or options.get("cache_dtype", "fp8") not in VALID_CACHE_DTYPES
    ):
        raise ValueError("Unknown quantization or cache format")
    if deep and (spec.native_quant in ("stq_175", "stq_270") or deep_fp4):
        # Match the dedicated DeepSeek engine, including the default 24 GiB cap.
        if options.get("target_memory_gb") is None:
            options["target_memory_gb"] = 24
        if options.get("reserve_memory_gb") is None:
            options["reserve_memory_gb"] = 4
    plan = plan_training_fit(spec, hardware=hw, backend=backend, **options)
    route = plan.recommended_backend
    issues, cautions = [], []
    status = "experimental" if local else "estimate_only"
    assets = ["mlx", "mlx_lm"] if route == "mlx" else ["torch", "transformers", "accelerate"]
    export = "MLX adapter" if route == "mlx" else "PEFT adapter"
    generation = "Check an external runner with this exact model and adapter."
    if (
        route == "mlx"
        and supports_direct_answers(kind)
        and objective == "sft"
        and not options.get("purge_prefix_shards")
    ):
        generation = "Built-in greedy answers with the full checkpoint."
    if deep:
        assets = ["mlx", "exl3_mlx"]
        export = "Native DeepSeek layer-39 adapter"
        generation = "Needs the complete pack and a Sushi build with DeepSeek LoRA support."
    elif m5:
        assets = ["mlx"]
        export = "MLX + Sushi wide1 adapter (optional folded FAST6-G1 pack)"
        generation = "Fold trunk LoRA into a Sushi pack and serve with Sushi v1.11+."
    if not local:
        export = generation = "Check a local checkpoint first."
        if root.is_absolute() or root.exists() or spec.model_id.startswith("."):
            issues.append(
                "Choose a local model directory containing config.json (or params.json for Mistral 5)."
            )
        else:
            cautions.append(
                "No local config.json. The estimate uses a preset or generic dimensions. Plan again on a downloaded checkpoint."
            )
        if check_files:
            issues.append("File inspection needs a local model directory.")
    else:
        if has_config:
            raw = json.loads((root / "config.json").read_text())
            text = raw.get("text_config", raw)
            if not text.get("model_type", raw.get("model_type")) or not text.get(
                "num_hidden_layers", text.get("n_layer")
            ):
                issues.append("config.json must identify the model type and layer count.")
        else:
            raw = json.loads((root / "params.json").read_text())
            text = raw
            if not (raw.get("hybrid_layer_pattern") or raw.get("wide_residual")) or not raw.get("n_layers"):
                issues.append("params.json must define Mistral 5 hybrid_layer_pattern/wide_residual and n_layers.")
        if options.get("purge_prefix_shards"):
            issues.append(
                "Keep local checkpoint files. Purging is only supported with disposable remote staging."
            )
        _files(
            root,
            deep,
            require_cache,
            check_files,
            issues,
            cautions,
            boundary=plan.boundary_layer,
            publisher=deep_fp4,
            ink_boundary=spec.min_safe_boundary if ink else None,
            mistral5=m5,
        )
        if (qwen and raw.get("model_type") == "qwen4_moe" and text.get("split_ngram_parts") == 128
                and not require_cache and not issues):
            from .qwen_pack import check_bf16

            try:
                check_bf16(root)
            except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
                issues.append(f"Check Qwen4 BF16 n-grams. {exc}")
        if deep_fp4 and "omlx_deepseek_v41" in raw:
            issues.append(
                "DeepSeek oQ4e has a different tensor layout. Use a compatible Sushi STQ 1.75 bpw pack."
            )
        if ink and not ink_small:
            loop = text.get("loop_config") or {}
            if (
                spec.num_layers != 24
                or text.get("n_layers_per_attn_res_block", 6) != 6
                or (loop.get("core_start"), loop.get("core_end"), loop.get("num_passes"))
                != (6, 18, 3)
            ):
                issues.append(
                    "Inkling 2 Mini requires 24 layers and three passes through layers 6–17."
                )
        if ink_small and (
            spec.num_layers != 48
            or text.get("n_layers_per_attn_res_block", 6) != 6
            or text.get("loop_config")
        ):
            issues.append(
                "Expected 48 non-recurrent Inkling 2 Small layers with six-layer residual blocks."
            )
        if deep and (spec.num_layers != 40 or text.get("engram_layer_ids") != [1, 14]):
            issues.append("Expected a 40-layer DeepSeek Flash pack with Engram at layers 1 and 14.")
        if qwen and spec.native_quant == "stq_4" and raw.get("expert_quant", {}).get("k") != 4:
            issues.append("This Qwen4 STQ loader requires 4-bit experts.")
        if (
            route == "mlx"
            and hw.accelerator == "metal"
            and objective == "sft"
            and (
                (
                    kind.startswith("qwen4_moe")
                    and spec.native_quant == "stq_4"
                    and spec.num_layers == 40
                    and spec.hidden_size == 2048
                    and plan.boundary_layer in (38, 39)
                )
                or (
                    deep
                    and spec.native_quant == "stq_175"
                    and spec.hidden_size == 5120
                    and "1017" in root.name
                )
                or (
                    kind == "inkling2_loop_text"
                    and spec.native_quant == "nvfp4"
                    and spec.hidden_size == 2304
                    and spec.num_experts == 128
                    and plan.boundary_layer == 18
                    and (root / "hf_quant_config.json").is_file()
                    and (root / "model.safetensors.index.json").is_file()
                )
                or (
                    kind == "qwen2"
                    and spec.native_quant is None
                    and spec.hidden_size == 896
                    and spec.num_layers == 24
                )
            )
        ):
            status = "tested"
        if remote:
            cautions.append("Check installed packages on the worker.")
        else:
            if ink:
                assets.append("mlx_vlm")
            for package in assets:
                if find_spec(package) is None:
                    hint = {
                        "exl3_mlx": " Add mlx-stq-trainer/src to PYTHONPATH.",
                        "mlx_vlm": (
                            " Run uv sync --extra inkling."
                            if sys.platform == "darwin"
                            # The inkling extra is Apple-only; Linux needs the MLX CUDA build.
                            else " Run uv pip install 'mlx[cuda12]==0.32.5' 'mlx-lm==0.32.2'"
                            " 'mlx-vlm==0.8.4'."
                        ),
                    }.get(package, "")
                    issues.append(f"Missing Python module {package}." + hint)

    fixed = 39 if deep else spec.min_safe_boundary if ink else None
    if ink_small:
        if spec.native_quant == "mlx_affine4":
            issues.append(
                "Inkling 2 Small oQ4e is unsupported. Use the publisher NVFP4/MXFP8 pack."
            )
        cautions.append(
            "Small uses 48 distinct layers. The full publisher pack still needs training and memory validation."
        )
    requested = options.get("boundary_layer")
    if requested is not None and not spec.min_safe_boundary <= requested < spec.num_layers:
        issues.append(
            f"Choose a boundary from {spec.min_safe_boundary} through {spec.num_layers - 1}."
        )
    if fixed is not None and plan.boundary_layer != fixed:
        issues.append(f"Use boundary layer {fixed} for this model.")
    if (ink or deep or m5 or (qwen and spec.native_quant)) and route != "mlx":
        issues.append("Select the MLX backend for this checkpoint.")
    if m5 and objective == "looped_sft":
        issues.append("Mistral 5 supports SFT or DPO, not looped_sft.")
    if (deep or ink) and objective != "sft":
        issues.append("Use supervised fine-tuning with this training path.")
    if deep:
        if spec.native_quant not in ("stq_175", "stq_270") or plan.quant_mode not in ("stq_175", "stq_270"):
            issues.append(
                "Use a local Sushi STQ pack (1.75 bpw or 2.7 bpw). Publisher FP8/FP4 and oQ4e are unsupported."
            )
            export = generation = "Unavailable for this layout."
        elif "1214" in spec.model_id:
            cautions.append(
                "Flash 1214 STQ requires independent validation. Keep its states and adapters separate from 1017."
            )
        if options.get("batch_size", 1) != 1 or options.get("purge_prefix_shards"):
            issues.append("DeepSeek requires batch size 1 and retained shards.")
    if qwen and spec.native_quant and plan.quant_mode != spec.native_quant:
        cautions.append(
            f"Use auto quantization to match the {spec.native_quant} checkpoint. The loader uses the stored format."
        )
        status = "experimental" if local else status
    if options.get("lora_rank", 16) == 0 and objective != "looped_sft":
        issues.append("Choose a positive LoRA rank for adapter training.")
    if not plan.fits_in_memory:
        cautions.append(
            "Try fewer suffix layers, a shorter sequence or a smaller batch. Measure a step before a long run."
        )
    if plan.machine_budget_gb > hw.accelerator_total_gb:
        cautions.append(
            "The target exceeds physical accelerator memory. This is a simulated budget."
        )
    elif plan.training_peak_gb > hw.accelerator_free_gb:
        cautions.append("Estimated training memory exceeds the currently free accelerator memory.")
    if require_cache:
        cautions.append(
            "Cached training requires matching states for every row. New prompts need the original prefix."
        )
    elif plan.cache_disk_gb > hw.disk_free_gb:
        cautions.append(
            "The estimated boundary cache exceeds free space. Choose a larger cache volume."
        )
    elif not deep and plan.cache_disk_gb + plan.bf16_uncompressed_cache_gb > hw.disk_free_gb:
        cautions.append(
            "Temporary BF16 states plus the boundary cache could exhaust available disk space."
        )

    counts = {1, 2, 4, 8, plan.trainable_layers}
    if fixed is not None:
        counts = {spec.num_layers - fixed}
    choices = []
    for width in sorted(counts):
        boundary = spec.num_layers - width
        if width <= 0 or boundary < spec.min_safe_boundary:
            continue
        variant = plan_training_fit(
            spec, hardware=hw, backend=backend, **dict(options, boundary_layer=boundary)
        )
        choices.append(
            {
                key: getattr(variant, key)
                for key in (
                    "boundary_layer",
                    "trainable_layers",
                    "training_peak_gb",
                    "precache_peak_gb",
                    "fits_in_memory",
                )
            }
        )

    if issues:
        status = "blocked"
    summaries = {
        "tested": "This training route has been tested. Confirm the exact checkpoint with a short run.",
        "experimental": "Experimental configuration. Check a short run and reload the adapter.",
        "estimate_only": "Memory estimate only. Local weights and runtime are unverified.",
        "blocked": "Resolve the compatibility issues before running this configuration.",
    }
    return dict(
        plan.to_dict(),
        disk_free_gb=hw.disk_free_gb,
        layer_options=choices,
        compatibility=dict(
            status=status,
            summary=summaries[status],
            issues=issues,
            cautions=cautions,
            export=export,
            generation=generation,
        ),
    )
