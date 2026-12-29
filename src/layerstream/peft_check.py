"""Independent local PEFT readback for dense checkpoints small enough for full CPU inference."""

import hashlib
import json
import math
from pathlib import Path

import psutil

from .config import RunConfig
from .data import SimpleTokenizerAdapter, prepare_dataset
from .datasets import matches_question_bank
from .verify import inspect_export


def verify_peft_cpu(directory: Path) -> dict:
    """Run the same validation token IDs in Transformers, including an adapter-off control."""
    cfg = RunConfig.load(directory / "run_config.json")
    info = inspect_export(directory)
    root = Path(cfg.model).expanduser()
    weights = root / "model.safetensors"
    if (
        info.get("native_text_adapter", True)
        or "peft" in info["unmapped_targets"]
        or not weights.is_file()
        or not (root / "tokenizer.json").is_file()
    ):
        raise ValueError(
            "PEFT CPU checks need a compatible local dense model.safetensors and tokenizer.json. Use ordinary verify for native packs."
        )
    config = json.loads((root / "config.json").read_text())
    if config.get("quantization_config") or config.get("quantization") or config.get("num_experts"):
        raise ValueError("Use ordinary verify for quantized or MoE checkpoints")
    report = json.loads((directory / "eval_report.json").read_text())
    if report.get("exports", {}).get("sha256") != json.loads(
        (directory / "export_manifest.json").read_text()
    ).get("sha256"):
        raise ValueError("Evaluation report is for a different adapter")
    expected = report["builtin"]
    tok = SimpleTokenizerAdapter.load(root, config["vocab_size"])
    data = prepare_dataset(
        cfg.data, tok, val_data_path=cfg.val_data, seed=cfg.seed, max_seq_len=cfg.max_seq_len
    )
    rows = (data.val or data.train)[: expected["num_evaluated"]]
    if not rows or len(rows) != expected["num_evaluated"]:
        raise ValueError("Validation rows missing")
    bank = directory / "questions.json"
    if bank.is_file() and not matches_question_bank(json.loads(bank.read_text()), rows[:32]):
        raise ValueError("Validation questions changed since training")
    # Allow room for conversion to FP32, dense attention and a vocabulary-sized logit buffer.
    length = max(x.seq_len for x in rows)
    estimate = (
        weights.stat().st_size * 3
        + 2**30
        + 12 * length * (config["vocab_size"] + length * config["num_attention_heads"])
    )
    if estimate > psutil.virtual_memory().available:
        raise ValueError(
            "Insufficient available host memory for full FP32 inference. Use ordinary verify."
        )
    try:
        import torch
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise ImportError(
            "Install the LayerStream torch extra to check Transformers and PEFT"
        ) from exc

    model, loading = AutoModelForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        device_map="cpu",
        torch_dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise ValueError("The Transformers loader could not bind the complete base model")
    model.eval()

    @torch.inference_mode()
    def score(m):
        digest = hashlib.sha256()
        total = correct = count = 0
        for row in rows:
            y = torch.tensor(row.labels[1:])
            mask = y != -100
            z = m(torch.tensor([row.input_ids[:-1]]), use_cache=False).logits[0][mask].float()
            if not torch.isfinite(z).all():
                raise ValueError("Non-finite CPU logits")
            digest.update(z.contiguous().numpy().tobytes())
            total += float(torch.nn.functional.cross_entropy(z, y[mask], reduction="sum"))
            correct += int((z.argmax(-1) == y[mask]).sum())
            count += len(z)
        if not count:
            raise ValueError("No supervised validation tokens")
        return dict(
            nll=total / count,
            correct_tokens=correct,
            supervised_tokens=count,
            logits_sha256=digest.hexdigest(),
        )

    base = score(model)
    folder = directory / "exported_adapters" / "peft"
    tuned = PeftModel.from_pretrained(model, str(folder), local_files_only=True).eval()
    loaded = {
        k.replace(".default.", "."): v.detach()
        for k, v in tuned.named_parameters()
        if ".lora_" in k
    }
    saved = load_file(folder / "adapter_model.safetensors")
    if loaded.keys() != saved.keys() or not all(
        torch.equal(v, loaded[k]) for k, v in saved.items()
    ):
        raise ValueError("PEFT did not bind every exported LoRA matrix exactly")
    with tuned.disable_adapter():
        if score(tuned) != base:
            raise ValueError("Disabled PEFT adapter failed to reproduce the full CPU base logits")
    adapted = score(tuned)
    if adapted["logits_sha256"] == base["logits_sha256"]:
        raise ValueError("The loaded PEFT adapter had no observable effect on validation logits")
    for key, metrics in (("base", base), ("adapter", adapted)):
        if metrics["supervised_tokens"] != expected[key]["supervised_tokens"] or not math.isfinite(
            metrics["nll"]
        ):
            raise ValueError("Validation token count changed or non-finite loss")
        metrics["layerstream_nll"] = expected[key]["nll"]
        metrics["nll_difference"] = metrics["nll"] - metrics["layerstream_nll"]
    return dict(
        model=cfg.model,
        engine="Transformers PEFT CPU FP32",
        rows=len(rows),
        loaded_tensors=len(loaded),
        disabled_logits_match=True,
        adapter_changed_logits=True,
        base=base,
        adapter=adapted,
        adapter_sha256=info["sha256"]["peft/adapter_model.safetensors"],
        note="NLL differences compare two runtimes and precisions. Only PEFT tensor binding and the adapter-off control are checked for exact equality.",
    )
