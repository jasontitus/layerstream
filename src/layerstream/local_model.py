"""Local, adapter-only Mac bundles. No model downloads, arbitrary commands or global settings."""

import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

import yaml

from .config import RunConfig, resolve_model_spec
from .deepseek_eval import identity, sha
from .qwen_pack import check_bf16, compose
from .telemetry import json_file
from .verify import inspect_export
from .warm import supported_model

CTX = 4096
WEIGHTS = {
    "qwen4": ("adapters.safetensors",),
    "mini": ("adapter_model.safetensors", "adapter_config.json"),
}
RECIPE = ("boundary_layer", "target_modules", "lora_rank", "lora_alpha", "lora_layers")


def selected(path):
    if not (path / "search.json").is_file():
        return path, "manual"
    study = json_file(path / "search.json", {})
    name = study.get("winner")
    if (
        study.get("state") != "Complete"
        or not isinstance(name, str)
        or not re.fullmatch(r"confirm-(?:all|subset)(?:-\d+)?", name)
        or (path / name).is_symlink()
    ):
        raise ValueError("Choose a completed search with a confirmed candidate")
    return path / name, study.get("decision", "development_only")


def family(model):
    spec = resolve_model_spec(str(model))
    if not supported_model(spec):
        raise ValueError("Choose Qwen4 STQ or MLX 4-bit, or publisher Inkling 2 Mini")
    if spec.model_type.startswith("qwen4"):
        check_bf16(model)
        return "qwen4"
    return "mini"


def convert_mini(source, out):
    from safetensors.numpy import load_file, save_file

    config = json.loads((source / "adapter_config.json").read_text())
    config.pop("base_model_name_or_path", None)
    tensors = load_file(source / "adapter_model.safetensors")
    converted = {}
    for key, value in tensors.items():
        if not re.fullmatch(
            r"base_model\.model\.model\.layers\.\d+\.self_attn\.[qkvo]_proj\.lora_[AB]\.weight", key
        ):
            raise ValueError("This mlx-serve profile supports Mini attention projections only")
        converted[key.replace("model.model.layers.", "model.layers.", 1)] = value
    save_file(converted, out / "adapter_model.safetensors")
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))


def _launcher(path, code):
    path.write_text(
        '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexport PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"\n'
        + code
        + "\n"
    )
    path.chmod(0o700)


def _write_clients(out, alias, port):
    (out / "omp").mkdir(mode=0o700)
    provider = dict(
        baseUrl=f"http://127.0.0.1:{port}/v1",
        api="openai-completions",
        apiKey="local",
        compat=dict(
            supportsDeveloperRole=False, supportsReasoningEffort=False, maxTokensField="max_tokens"
        ),
        models=[
            dict(
                id=alias,
                name=alias,
                contextWindow=CTX,
                maxTokens=1024,
                reasoning=False,
                input=["text"],
            )
        ],
    )
    (out / "omp/models.yml").write_text(yaml.safe_dump(dict(providers=dict(layerstream=provider))))
    python = shlex.quote(sys.executable)
    _launcher(
        out / "Run.command",
        f'if [ -x {python} ]; then exec {python} -I -m layerstream.cli serve "$PWD"; fi\nexec layerstream serve "$PWD"',
    )
    _launcher(
        out / "Open OMP.command",
        f'export PI_CODING_AGENT_DIR="$PWD/omp"\nexec omp --no-tools --no-skills --no-context-files --no-rules --no-title --no-session --system-prompt "Respond concisely." --model layerstream/{alias}',
    )


def bundle(path, out, port=12345):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Choose a port between 1024 and 65535")
    run, decision = selected(path.expanduser().resolve(strict=True))
    if json_file(run / "status.json", {}).get("state") != "completed":
        raise ValueError("Choose a completed run")
    cfg = RunConfig.load(run / "run_config.json")
    inspection = inspect_export(run)
    if inspection["integrity"] != "matched_export_sha256" or any(
        "All LoRA updates" in s for s in inspection["warnings"]
    ):
        raise ValueError("Choose a sealed, nonzero LayerStream LoRA export")
    model = Path(cfg.model).expanduser().resolve(strict=True)
    kind = family(model)
    base = identity(model)
    recipe = {k: getattr(cfg, k) for k in RECIPE}
    recipe["lora_layers"] = sorted(inspection["layers"])
    out = out.expanduser().absolute()
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    src = run / "exported_adapters"
    if kind == "mini":
        convert_mini(src / "peft", out)
    else:
        shutil.copyfile(src / "mlx_adapter/adapters.safetensors", out / "adapters.safetensors")
    hashes = {k: sha(out / k) for k in WEIGHTS[kind]}
    alias = f"layerstream-{kind}-{hashes[WEIGHTS[kind][0]][:12]}"
    data = dict(
        version=1,
        kind=kind,
        model=str(model),
        base=base,
        hashes=hashes,
        alias=alias,
        port=port,
        decision=decision,
        recipe=recipe,
        tensors=inspection["tensors"],
    )
    _write_clients(out, alias, port)
    (out / "bundle.json").write_text(json.dumps(data, indent=2))
    return data


def serve(out, model=None):
    out = out.expanduser().resolve(strict=True)
    d = json.loads((out / "bundle.json").read_text())
    kind, alias, port = d["kind"], d["alias"], d["port"]
    if (
        d["version"] != 1
        or kind not in WEIGHTS
        or type(port) is not int
        or not 1024 <= port <= 65535
        or not re.fullmatch(f"layerstream-{kind}-[0-9a-f]{{12}}", alias)
        or set(d["recipe"]) != set(RECIPE)
    ):
        raise ValueError("Invalid local bundle")
    model = (model or Path(d["model"])).expanduser().resolve(strict=True)
    if identity(model) != d["base"] or family(model) != kind:
        raise ValueError("Base metadata mismatch. Use the original training pack.")
    if alias != f"layerstream-{kind}-{d['hashes'][WEIGHTS[kind][0]][:12]}":
        raise ValueError("The model ID does not match the adapter")
    if {k: sha(out / k) for k in WEIGHTS[kind]} != d["hashes"]:
        raise ValueError("The adapter files changed")
    print(f"{alias} on http://127.0.0.1:{port}/v1", flush=True)
    if kind == "mini":
        binary = shutil.which("mlx-serve")
        if not binary:
            raise ValueError("Install mlx-serve with --lora-module support to run Inkling Mini")
        os.execv(
            binary,
            [
                binary,
                "--serve",
                "--model",
                str(model),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--ctx-size",
                str(CTX),
                "--no-vision",
                "--max-concurrent",
                "1",
                "--lora-module",
                f"{alias}={out}",
            ],
        )
    from .local_chat import Qwen
    from .local_chat import serve as chat

    engine = Qwen(model, out / "adapters.safetensors", d["recipe"], d["tensors"])
    chat(engine, alias, port, CTX)


def add_local(sub):
    view = sub.add_parser("qwen-bf16", help="Link MLX Qwen4 weights to the original BF16 PLE table")
    view.add_argument("model", type=Path)
    view.add_argument("--ngrams", type=Path, required=True)
    view.add_argument("--output", type=Path, required=True)
    make = sub.add_parser(
        "bundle", help="Package a finished run or selected search adapter for this Mac"
    )
    make.add_argument("run", type=Path)
    make.add_argument("--port", type=int, default=12345)
    make.add_argument("--output", type=Path, required=True)
    start = sub.add_parser("serve", help="Run a trusted local bundle on loopback")
    start.add_argument("folder", type=Path)
    start.add_argument("--model", type=Path, help="Relocated copy of the same base pack")

    def command(a):
        try:
            if hasattr(a, "ngrams"):
                print(compose(a.model, a.ngrams, a.output))
            elif hasattr(a, "run"):
                d = bundle(a.run, a.output, a.port)
                print(f"{d['alias']} ({d['decision']})\n{a.output}/Run.command")
            else:
                serve(a.folder, a.model)
        except (ValueError, OSError, KeyError, TypeError) as e:
            raise SystemExit(str(e)) from e
        return 0

    for parser in (view, make, start):
        parser.set_defaults(func=command)


def choices(root):
    """Only direct Studio runs and completed searches up to three levels below runs/."""
    found = []
    for pattern in (
        "*/export_manifest.json",
        "*/search.json",
        "*/*/search.json",
        "*/*/*/search.json",
    ):
        for file in root.glob(pattern):
            path = file.parent
            try:
                if file.resolve() != file or any(
                    part.startswith(".") for part in path.relative_to(root).parts
                ):
                    continue
                run, decision = selected(path)
                if any(
                    (run / name).is_symlink()
                    for name in (
                        "run_config.json",
                        "status.json",
                        "export_manifest.json",
                        "exported_adapters",
                    )
                ):
                    continue
                if (
                    not json_file(run / "export_manifest.json", {}).get("sha256")
                    or json_file(run / "status.json", {}).get("state") != "completed"
                ):
                    continue
                cfg = json_file(run / "run_config.json", {})
                if (
                    cfg.get("quant_mode") not in ("stq_4", "mlx_affine4", "nvfp4", "auto")
                    or cfg.get("objective") != "sft"
                    or cfg.get("train_full_suffix")
                ):
                    continue
                model = Path(cfg["model"]).expanduser()
                meta = json_file(model / "config.json", {})
                kind = meta.get("text_config", meta).get("model_type", "")
                if not kind.startswith(("qwen4_moe", "inkling2_loop")):
                    continue
                found.append(
                    dict(
                        path=str(path),
                        name=str(path.relative_to(root)),
                        model=model.name,
                        decision=decision,
                        modified=file.stat().st_mtime,
                    )
                )
            except (ValueError, TypeError, AttributeError, OSError, KeyError, RuntimeError):
                continue
    return sorted(
        found, key=lambda x: (x["decision"] == "meets_target", x["modified"]), reverse=True
    )
