"""Inspect portable LoRA copies on CPU, then replay validation with the original suffix."""

import json
import math
import re
from pathlib import Path

import numpy as np

from .backends import create_backend
from .config import RunConfig
from .data import SimpleTokenizerAdapter, prepare_dataset
from .datasets import question_bank
from .deepseek_eval import META, sha
from .quant_cache import PackedBoundaryCache

_FORMATS = {
    "mlx_adapter": "adapters.safetensors",
    "peft": "adapter_model.safetensors",
    "sushi_adapter": "adapter.safetensors",
}


_M5_META = ("params.json", "tekken.json", "consolidated.safetensors.index.json")


def _fingerprints(root: Path, model: Path) -> dict:
    files = {}
    for folder, name in _FORMATS.items():
        for filename in ("adapter_config.json", name):
            path = root / folder / filename
            if not path.is_file() or path.resolve() != root.resolve() / folder / filename:
                raise ValueError(f"Missing or redirected adapter file: {folder}/{filename}")
            files[f"{folder}/{filename}"] = sha(path)
    meta_keys = list(dict.fromkeys([*META, *_M5_META]))
    return {
        "files": files,
        "model_metadata": {key: sha(model / key) for key in meta_keys if (model / key).is_file()},
    }


def seal_export(
    root: Path,
    cfg: RunConfig,
    manifest: dict,
    *,
    backend: str | None = None,
    validation_key: str | None = None,
) -> None:
    """Bind a standard SFT run to the exact files emitted by its exporter."""
    if cfg.objective == "sft" and not cfg.train_full_suffix and cfg.lora_rank:
        if not manifest.get("num_lora_tensors"):
            raise ValueError("No LoRA tensors exported. Check the selected layers and projections.")
        manifest["sha256"] = _fingerprints(root, Path(cfg.model).expanduser())
        manifest["training_backend"] = backend or cfg.backend
        manifest["validation_key"] = validation_key


def _check_factors(root, manifest, cfg, layers):
    """Compare every exported matrix in its native layout, one factor at a time."""
    from contextlib import ExitStack

    from safetensors import safe_open

    with ExitStack() as stack:
        mlx, peft, sushi = [
            stack.enter_context(safe_open(root / folder / filename, framework="np"))
            for folder, filename in _FORMATS.items()
        ]
        count = manifest["num_lora_tensors"]
        if not count or any(len(source.keys()) != count for source in (mlx, peft, sushi)):
            raise ValueError("Missing or extra LoRA tensors in the export")
        names = {k.removesuffix(".lora_a") for k in mlx.keys() if k.endswith(".lora_a")}
        if {f"{name}.lora_{part}" for name in names for part in "ab"} != set(mlx.keys()):
            raise ValueError("Incomplete or unexpected pair in MLX adapter")
        peft_keys, sushi_keys = set(peft.keys()), set(sushi.keys())
        paths = set()
        observed = set()
        inactive = 0
        for site in sorted(names):
            match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", site)
            if not match or int(match[1]) not in layers:
                raise ValueError(f"Unexpected LoRA site: {site}")
            paths.add(match[2])
            observed.add(int(match[1]))
            active = True
            for part in "ab":
                key = f"{site}.lora_{part}"
                peft_key = f"base_model.model.{site}.lora_{part.upper()}.weight"
                sushi_key = key.replace("model.layers.", "blocks.", 1)
                if peft_key not in peft_keys or sushi_key not in sushi_keys:
                    raise ValueError(f"Missing export counterpart for {key}")
                arr = mlx.get_tensor(key)
                if (
                    arr.ndim != 2
                    or arr.shape[1 if part == "a" else 0] != cfg.lora_rank
                    or not arr.size
                    or arr.dtype != np.float32
                    or not np.isfinite(arr).all()
                ):
                    raise ValueError(f"Invalid shape, dtype or non-finite values in {key}")
                for name, value in (
                    ("PEFT", peft.get_tensor(peft_key).T),
                    ("Sushi", sushi.get_tensor(sushi_key)),
                ):
                    if value.dtype != arr.dtype or not np.array_equal(value, arr):
                        raise ValueError(f"{name} factor mismatch for {key}")
                active &= bool(np.any(arr))
            inactive += int(not active)
        if observed != set(layers):
            raise ValueError("Exported LoRA layers differ from adapter_config.json")
        return sorted(paths), inactive


def _deepseek_layout(model: Path) -> str:
    """Distinguish physical layouts even when their text configuration is identical."""
    raw = json.loads((model / "config.json").read_text())
    cfg = raw.get("text_config", raw)
    expected = dict(
        num_hidden_layers=40,
        hidden_size=5120,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        engram_layer_ids=[1, 14],
    )
    if raw.get("model_type") != "deepseek_v41" or any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the supported 40-layer DeepSeek Flash text architecture")
    if "omlx_deepseek_v41" in raw:
        raise ValueError("The oQ4e layout cannot use the publisher or STQ deployment profile")
    mapping = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    targets = ("layers.39.attn.wq_a", "layers.39.attn.wo_b")
    if raw.get("expert_quant", {}).get("format") == "stq":
        if all(
            f"{target}.{part}" in mapping
            for target in targets
            for part in ("suh", "svh", "trellis")
        ):
            return "sushi_stq"
    else:
        quant = raw.get("quantization_config", {})
        if (
            quant.get("quant_method") == "fp8"
            and quant.get("expert_dtype") == "fp4"
            and all(
                f"{target}.{part}" in mapping
                for target in (*targets, "layers.39.ffn.experts.0.w1")
                for part in ("weight", "scale")
            )
        ):
            return "publisher_fp8_fp4"
    raise ValueError(
        "Unrecognized layer-39 projection layout. Use the exact DeepSeek training pack."
    )


def inspect_export(directory: Path, *, model_dir: Path | None = None) -> dict:
    """CPU-only integrity and route checks. No model load, downloads or server launch."""
    cfg = RunConfig.load(directory / "run_config.json")
    if cfg.objective != "sft" or cfg.train_full_suffix or not cfg.lora_rank:
        raise ValueError("Adapter verification requires suffix LoRA SFT")
    manifest = json.loads((directory / "export_manifest.json").read_text())
    root = directory / "exported_adapters"
    model = model_dir or Path(cfg.model).expanduser()
    warnings = []
    result = dict(
        model=cfg.model,
        rank=cfg.lora_rank,
        warnings=warnings,
        external_runtime_verified=False,
        quant_mode=cfg.quant_mode,
    )
    if "deepseek" in manifest:
        from safetensors.numpy import load_file

        from .deepseek_eval import checked_adapter
        from .gguf_export import convert_tensors

        native = root / "deepseek"
        if any(
            (native / name).resolve()
            != directory.resolve() / "exported_adapters" / "deepseek" / name
            for name in ("adapter_config.json", "adapter.safetensors")
        ):
            raise ValueError("Refusing a redirected DeepSeek adapter")
        meta = checked_adapter(native, model, cfg)
        layout = _deepseek_layout(model)
        values = load_file(native / "adapter.safetensors")
        convert_tensors(values, cfg.lora_rank)
        if cfg.boundary_layer != 39:
            raise ValueError("Expected the DeepSeek layer-39 boundary")
        if layout == "sushi_stq":
            warnings.append(
                "The STQ replay path was validated on Flash 1017. Keep the exact training pack."
            )
            route = "Use built-in validation or Sushi with native DeepSeek layer-39 LoRA support."
        else:
            warnings.append(
                "Publisher FP8/FP4 support is experimental. An STQ adapter cannot be substituted."
            )
            route = "Use the publisher validation path. Verify the exact revision independently before deployment."
        return dict(
            result,
            layers=[39],
            targets=["attn.linears.wq_a", "attn.linears.wo_b"],
            tensors=len(values),
            layout=layout,
            integrity="matched_native_sha256",
            sha256=meta["adapter_sha256"],
            deployment=route,
        )
    hashes = _fingerprints(root, model)
    recorded = manifest.get("sha256")
    if recorded is not None and hashes != recorded:
        raise ValueError("Adapter or base metadata checksum changed since export")
    if recorded is None:
        warnings.append(
            "Legacy run. Export copies agree, but no training-time checksums were saved."
        )
    if not hashes["model_metadata"]:
        warnings.append("No local model metadata was available to compare.")
    else:
        warnings.append(
            "Metadata hashes do not authenticate the full base weights. Keep the exact training pack."
        )
    mlx, peft, sushi = [
        json.loads((root / d / "adapter_config.json").read_text()) for d in _FORMATS
    ]
    rank, alpha, k = cfg.lora_rank, cfg.lora_alpha, cfg.boundary_layer
    scale = alpha / rank
    params = mlx.get("lora_parameters", {})
    layers = peft.get("layers_to_transform", [])
    if (
        not math.isfinite(scale)
        or mlx.get("fine_tune_type") != "lora"
        or params.get("rank") != rank
        or params.get("scale") != scale
        or params.get("alpha") != alpha
        or peft.get("peft_type") != "LORA"
        or peft.get("task_type") != "CAUSAL_LM"
        or peft.get("r") != rank
        or peft.get("lora_alpha") != alpha
        or peft.get("base_model_name_or_path") != cfg.model
        or peft.get("use_rslora")
        or peft.get("use_dora")
        or peft.get("rank_pattern")
        or peft.get("alpha_pattern")
        or sushi.get("format") != "layerstream-sushi-wide1"
        or sushi.get("base_model") != cfg.model
        or sushi.get("rank") != rank
        or sushi.get("scale") != scale
        or sushi.get("boundary_layer") != k
    ):
        raise ValueError("Adapter metadata, rank, base model or scaling mismatch")
    n = mlx.get("num_layers")
    if (
        not isinstance(n, int)
        or k is None
        or not layers
        or not all(isinstance(i, int) and k <= i < k + n for i in layers)
    ):
        raise ValueError("Adapter targets outside the trained suffix")
    if cfg.lora_layers is not None and sorted(layers) != cfg.lora_layers:
        raise ValueError("Exported layers do not match the requested LoRA layers")
    paths, inactive = _check_factors(root, manifest, cfg, layers)
    if inactive == manifest["num_lora_tensors"] // 2 or scale == 0:
        warnings.append("All LoRA updates are zero. Check supervision and optimizer settings.")
    native = bool(manifest.get("native_text_adapter")) or cfg.quant_mode.startswith("stq_")
    if (model / "config.json").is_file():
        config = json.loads((model / "config.json").read_text())
        model_type = str(
            config.get("text_config", config).get("model_type", config.get("model_type", ""))
        )
        result["model_type"] = model_type
        native |= model_type.startswith(("inkling2", "qwen4"))
        if model_type.startswith("inkling"):
            warnings.append(
                "Verify the exact Inkling size and quantization. Reduced fixtures cannot certify a full pack."
            )
    elif (model / "params.json").is_file():
        result["model_type"] = "mistral5"
        native = True
    unbound = {}
    for name, keys in (("peft", peft.get("target_modules", [])), ("mlx", params.get("keys", []))):
        missing = [
            p for p in paths if p not in keys and (name == "mlx" or p.split(".")[-1] not in keys)
        ]
        if missing:
            unbound[name] = missing
            warnings.append(
                f"{name} configuration does not list every exported projection. Use built-in evaluation."
            )
    return dict(
        result,
        integrity="matched_export_sha256" if recorded else "legacy_unsealed",
        sha256=hashes["files"],
        layers=layers,
        targets=paths,
        tensors=manifest["num_lora_tensors"],
        factors_match=True,
        unmapped_targets=unbound,
        native_text_adapter=native,
        deployment="Use LayerStream built-in evaluation. External adapter binding requires a compatible runtime."
        if native or unbound
        else "MLX and PEFT exports agree. Test the intended runtime with the same base before serving.",
    )


def _verify_deepseek(directory, cfg, expected, tolerance):
    from types import SimpleNamespace

    from .deepseek_eval import evaluate

    count = expected["num_evaluated"]
    actual = evaluate(
        directory, directory, cfg, {"limit": count}, lambda **kw: None, SimpleNamespace()
    )
    if actual["rows"] != count:
        raise ValueError("DeepSeek validation rows changed")
    result = dict(rows=count, loaded_tensors=4, peak_gib=actual["peak_gib"])
    for label, src in (("base", "base"), ("adapter", "final")):
        value = actual["scores"][src]["nll"]
        if not math.isclose(value, expected[label]["nll"], rel_tol=0, abs_tol=tolerance):
            raise ValueError(f"DeepSeek {label} validation loss changed")
        result[label + "_nll"] = value
    return result


def verify_adapter(directory: Path, tolerance: float = 1e-4) -> dict:
    cfg = RunConfig.load(directory / "run_config.json")
    inspection = inspect_export(directory)
    report = json.loads((directory / "eval_report.json").read_text())
    expected = report["builtin"]
    if inspection["integrity"] == "matched_native_sha256":
        return dict(_verify_deepseek(directory, cfg, expected, tolerance), export=inspection)
    manifest = json.loads((directory / "export_manifest.json").read_text())
    if report.get("exports", {}).get("sha256") != manifest.get("sha256"):
        raise ValueError("Evaluation report is for a different adapter")
    backend = create_backend(
        manifest.get("training_backend", cfg.backend),
        cfg.model,
        target_memory_gb=cfg.target_memory_gb,
        reserve_memory_gb=cfg.reserve_memory_gb,
    )
    tok = SimpleTokenizerAdapter.load(backend.streamer.model_dir, backend.spec.vocab_size)
    dataset = prepare_dataset(
        cfg.data, tok, val_data_path=cfg.val_data, seed=cfg.seed, max_seq_len=cfg.max_seq_len
    )
    rows = dataset.val or dataset.train
    rows = rows[: expected["num_evaluated"]]
    if not rows or len(rows) != expected["num_evaluated"]:
        raise ValueError("Validation rows missing")
    bank_file = directory / "questions.json"
    if bank_file.is_file():
        recorded = json.loads(bank_file.read_text())
        if question_bank([], rows[:32])["id"] != recorded["id"]:
            raise ValueError("Validation questions or supervision changed since training")
    k = cfg.boundary_layer
    if (
        not cfg.cache.cache_dir
        or not (Path(cfg.cache.cache_dir).expanduser() / "index.json").is_file()
    ):
        raise ValueError("Verification requires the original boundary cache")
    cache = PackedBoundaryCache(
        cfg.cache.cache_dir,
        {
            "backend_family": "hf-causal-lm",
            "boundary_layer": k,
            "hidden_size": backend.spec.hidden_size,
            "model_sha256": backend.streamer.identity_sha256(k),
        },
        cache_dtype=cfg.cache.cache_dtype,
        group_size=cfg.cache.group_size,
    )
    if manifest.get("validation_key"):
        from .trainer import _validation_key

        if _validation_key(cfg, rows, cache.binding, backend.name) != manifest["validation_key"]:
            raise ValueError("Validation rows, supervision or model binding changed since training")
    for row in rows:
        cache.get(row.cache_key, verify_checksum=True)
    backend.setup_suffix(k, cfg)
    fmt = "mlx_adapter" if backend.name == "mlx" else "peft"
    audit = backend.warmstart_weights(directory / "exported_adapters" / fmt)
    loaded = audit.get("copied", audit.get("copied_tensors"))
    missing = audit.get("skipped_missing", audit.get("skipped_missing_sites"))
    if loaded != inspection["tensors"] or missing or audit["skipped_shape_mismatch"]:
        raise ValueError(f"Incomplete exported adapter: {audit}")
    result = {"loaded_tensors": loaded, "rows": len(rows), "export": inspection}
    for label in ("base", "adapter"):
        reference = expected[label]
        recorded_questions = reference.get("questions", [])
        actual = backend.evaluate_nll(
            rows,
            cache,
            chunk_tokens=cfg.ce_chunk_tokens,
            adapter_enabled=label == "adapter",
            track_questions=bool(recorded_questions),
        )
        if recorded_questions:
            got = actual["questions"]
            if len(got) != len(recorded_questions):
                raise ValueError(f"{label} question count changed")
            for idx, (a, b) in enumerate(zip(got, recorded_questions, strict=True), 1):
                if a["exact"] != b["exact"] or not math.isclose(
                    a["nll"], b["nll"], abs_tol=tolerance, rel_tol=0
                ):
                    raise ValueError(f"{label} question {idx} failed verification")
            result[label + "_questions_verified"] = len(got)
        if actual["supervised_tokens"] != reference["supervised_tokens"] or not math.isclose(
            actual["nll"], reference["nll"], abs_tol=tolerance, rel_tol=0
        ):
            raise ValueError(f"{label} verification failed: {actual} vs {reference}")
        result[label + "_nll"] = actual["nll"]
    if hasattr(backend, "peak_memory_gb"):
        result["peak_gib"] = backend.peak_memory_gb()
    return result
