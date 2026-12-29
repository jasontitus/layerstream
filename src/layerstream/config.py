"""Configuration schemas, flagship model presets, and serialization for LayerStream."""

from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_BACKENDS = ("auto", "mlx", "torch")
VALID_OBJECTIVES = ("sft", "looped_sft", "dpo")
DEFAULT_DPO_SPAN_SHARES = "0.15,0.05,0.80"
VALID_QUANTS = (
    "auto",
    "nvfp4",
    "stq_4",
    "mlx_affine4",
    "stq_175",
    "stq_270",
    "exl3",
    "gsq_rco",
    "mxfp4",
    "nf4",
    "fp8",
    "int8",
    "bf16",
)
VALID_CACHE_DTYPES = ("fp8", "int4", "bf16")
VALID_EVAL_ENGINES = (
    "builtin",
    "sushi",
    "vllm",
    "llamacpp",
    "openai_http",
    "mlx-serve", "mlx_lm", "ollama", "lmstudio",
    "lm_eval",
    "custom_cmd",
)

# Effective bits-per-weight (including group scales/metadata) for planning & RCO targets
QUANT_EFFECTIVE_BPW: dict[str, float] = {
    "nvfp4": 5.5,
    "stq_4": 4.35,
    "mlx_affine4": 4.5,
    "stq_175": 1.85,
    "stq_270": 2.80,
    "gsq_rco": 2.25,
    "exl3": 2.80,
    "mxfp4": 4.25,
    "nf4": 4.50,
    "fp8": 8.50,
    "int8": 8.50,
    "bf16": 16.00,
}

CACHE_BYTES_PER_ELEM: dict[str, float] = {
    "int4": 0.6250,  # 4-bit + fp16 scale/zero per 32 elems (20 bytes / 32 elems = 3.2x smaller than BF16)
    "fp8": 1.0625,   # 8-bit + fp16 scale per 32 elems (34 bytes / 32 elems = 1.88x smaller than BF16)
    "bf16": 2.0000,  # exact 16-bit bfloat16 / float16
}


@dataclass
class ModelSpec:
    """Normalized structural metadata of a local or HuggingFace transformer model."""

    model_id: str
    model_type: str = "llama"
    num_layers: int = 32
    hidden_size: int = 4096
    intermediate_size: int = 14336
    vocab_size: int = 128256
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    total_params_b: float = 8.0
    active_params_b: float = 8.0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    expert_intermediate_size: int = 0
    hc_streams: int = 1  # >1 for HyperConnection multi-stream highways (DeepSeek-V4.1, Qwen3.8-Next)
    offload_lookup_gb: float = 0.0  # NVMe-mmap Engram / PLE tables (0 GB resident RAM needed)
    min_safe_boundary: int = 0  # e.g., 20 for DeepSeek-V4.1 shared compressed KV boundary
    recommended_freeze_tail: int = 0  # e.g., 2 to protect final readout layers beneath lm_head
    native_quant: str | None = None  # Detected on-disk format: stq_175, exl3, mxfp4, gsq_rco, etc.
    resolved: bool = True  # False when dimensions are heuristically estimated for an unknown model ID

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1

    @property
    def boundary_width(self) -> int:
        """Number of scalar activation values stored per token at a layer boundary."""
        return self.hidden_size * max(1, self.hc_streams)

    @property
    def params_per_layer(self) -> float:
        """Approximate parameter count of a single transformer block."""
        embed_and_head = 2.0 * self.vocab_size * self.hidden_size
        trunk_params = max(1e6, self.total_params_b * 1e9 - embed_and_head)
        return trunk_params / max(1, self.num_layers)

    def layer_bytes(self, bpw: float) -> int:
        return int(self.params_per_layer * (bpw / 8.0))

    def head_and_norm_bytes(self, bpw: float = 8.0) -> int:
        # Keep lm_head at >=8-bit or bf16 for output fidelity
        eff_bpw = max(bpw, 8.0) if bpw < 8.0 else bpw
        return int(self.vocab_size * self.hidden_size * (eff_bpw / 8.0))


# Built-in presets for flagship oversized models (used for instant offline planning & UI presets,
# and merged with on-disk config.json when present).
MODEL_PRESETS: dict[str, ModelSpec] = {
    "deepseek-v4.1-1017": ModelSpec(
        model_id="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        model_type="deepseek_v41",
        num_layers=40,
        hidden_size=5120,
        intermediate_size=12288,
        vocab_size=129280,
        num_attention_heads=64,
        num_key_value_heads=8,
        total_params_b=552.0,
        active_params_b=32.0,
        num_experts=384,
        num_experts_per_tok=6,
        expert_intermediate_size=2304,
        hc_streams=4,
        offload_lookup_gb=189.0,  # Engram L1/L14 banks (NVMe mmap = 0 GB RAM)
        min_safe_boundary=20,     # Layers 21..39 consume compressed KV from <=20
        recommended_freeze_tail=2,  # Freeze L38..39 readout guard by default in looped/coda runs
        native_quant="mxfp4",
    ),
    "deepseek-v4.1-stq-1.75bpw": ModelSpec(
        model_id="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw",
        model_type="deepseek_v41",
        num_layers=40,
        hidden_size=5120,
        intermediate_size=12288,
        vocab_size=129280,
        num_attention_heads=64,
        num_key_value_heads=8,
        total_params_b=552.0,
        active_params_b=32.0,
        num_experts=384,
        num_experts_per_tok=6,
        expert_intermediate_size=2304,
        hc_streams=4,
        offload_lookup_gb=189.0,
        min_safe_boundary=20,
        recommended_freeze_tail=2,
        native_quant="stq_175",
    ),
    "qwen3.8-flash-next": ModelSpec(
        model_id="Qwen/Qwen3.8-Flash-Next-FP8",
        model_type="qwen4_exp",
        num_layers=48,
        hidden_size=2560,
        intermediate_size=8192,
        vocab_size=248320,
        num_attention_heads=24,
        num_key_value_heads=2,
        total_params_b=180.0,
        active_params_b=6.0,
        num_experts=512,
        num_experts_per_tok=10,
        expert_intermediate_size=640,
        hc_streams=4,
        offload_lookup_gb=51.2,
        min_safe_boundary=16,
        recommended_freeze_tail=4,
        native_quant="fp8",
    ),
    "qwen4-35b-a3b": ModelSpec(
        model_id="Qwen/Qwen4-35B-A3B-FP8",
        model_type="qwen4_moe",
        num_layers=40,
        hidden_size=2048,
        intermediate_size=8192,
        vocab_size=248320,
        num_attention_heads=16,
        num_key_value_heads=2,
        total_params_b=35.0,
        active_params_b=3.4,
        num_experts=256,
        num_experts_per_tok=8,
        expert_intermediate_size=512,
        hc_streams=4,
        offload_lookup_gb=20.48,
        min_safe_boundary=12,
        recommended_freeze_tail=4,  # Freeze L36..39 readout guard (CHANGELOG / REVIEW §5.3)
        native_quant="fp8",
    ),
    "inkling-975b": ModelSpec(
        model_id="thinkingmachines/Inkling-975B",
        model_type="inkling",
        num_layers=66,
        hidden_size=7168,
        intermediate_size=18432,
        vocab_size=131072,
        num_attention_heads=64,
        num_key_value_heads=8,
        total_params_b=975.0,
        active_params_b=41.0,
        num_experts=256,
        num_experts_per_tok=6,
        expert_intermediate_size=3072,
        min_safe_boundary=36,       # 5:1 SWA-to-Global 6-layer macro-block boundary
        recommended_freeze_tail=2,
        native_quant="mxfp4",
    ),
    "inkling-2-small": ModelSpec(
        model_id="thinkingmachines/Inkling-2-Small",
        model_type="inkling2",
        hc_streams=9,  # embedding, seven completed blocks and the final partial block
        num_layers=48,
        hidden_size=4608,
        intermediate_size=2304,
        vocab_size=201024,
        num_attention_heads=48,
        num_key_value_heads=8,
        total_params_b=594.05,
        active_params_b=18.2,
        num_experts=384,
        num_experts_per_tok=8,
        expert_intermediate_size=2304,
        min_safe_boundary=47,
        native_quant="nvfp4",
    ),
    "inkling-2-mini": ModelSpec(
        model_id="thinkingmachines/Inkling-2-Mini",
        model_type="inkling2_loop_text",
        hc_streams=4,
        num_layers=24,
        hidden_size=2304,
        intermediate_size=6912,
        vocab_size=201024,
        num_attention_heads=24,
        num_key_value_heads=8,
        total_params_b=26.4,
        active_params_b=3.4,
        num_experts=128,
        num_experts_per_tok=8,
        expert_intermediate_size=1152,
        min_safe_boundary=18,
        recommended_freeze_tail=2,
        native_quant="nvfp4",
    ),
    "qwen3.8-27b": ModelSpec(
        model_id="Qwen/Qwen3.8-27B",
        model_type="qwen3",
        num_layers=64,
        hidden_size=5120,
        intermediate_size=25600,
        vocab_size=151936,
        num_attention_heads=40,
        num_key_value_heads=8,
        total_params_b=27.2,
        active_params_b=27.2,
        min_safe_boundary=24,
        recommended_freeze_tail=4,
    ),
    "qwen3-235b-a22b": ModelSpec(
        model_id="Qwen/Qwen3-235B-A22B",
        model_type="qwen3_moe",
        num_layers=94,
        hidden_size=4096,
        intermediate_size=12288,
        vocab_size=151936,
        num_attention_heads=64,
        num_key_value_heads=4,
        total_params_b=235.0,
        active_params_b=22.0,
        num_experts=128,
        num_experts_per_tok=8,
        expert_intermediate_size=1536,
    ),
    "llama-3.3-70b": ModelSpec(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        model_type="llama",
        num_layers=80,
        hidden_size=8192,
        intermediate_size=28672,
        vocab_size=128256,
        num_attention_heads=64,
        num_key_value_heads=8,
        total_params_b=70.6,
        active_params_b=70.6,
    ),
    "qwen3-32b": ModelSpec(
        model_id="Qwen/Qwen3-32B",
        model_type="qwen3",
        num_layers=64,
        hidden_size=5120,
        intermediate_size=25600,
        vocab_size=151936,
        num_attention_heads=64,
        num_key_value_heads=8,
        total_params_b=32.8,
        active_params_b=32.8,
    ),
    "gemma-3-27b": ModelSpec(
        model_id="google/gemma-3-27b-it",
        model_type="gemma3",
        num_layers=62,
        hidden_size=5376,
        intermediate_size=21504,
        vocab_size=262144,
        num_attention_heads=32,
        num_key_value_heads=16,
        total_params_b=27.4,
        active_params_b=27.4,
    ),
    # Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview-Sushi):
    # `dsa.sharing` across all 72 sublayers has `full` at [5, 12, 21, 30, 39, 48, 57, 64]
    # and `off` elsewhere (0 `shared` consumers), so no suffix layer consumes a prefix DSA KV
    # (`min_safe_boundary=0`); `Mistral5StreamingBackend` also persists a DSA KV sidecar if
    # a checkpoint uses `shared` DSA modes across a boundary.
    "nemochonk-nano": ModelSpec(
        model_id="beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi",
        model_type="mistral5",
        num_layers=72,
        hidden_size=3072,
        intermediate_size=12288,
        vocab_size=262144,
        num_attention_heads=16,
        num_key_value_heads=1,
        total_params_b=95.2,
        active_params_b=6.7,
        num_experts=512,
        num_experts_per_tok=10,
        expert_intermediate_size=4096,
        hc_streams=3,
        min_safe_boundary=0,
        recommended_freeze_tail=2,
        native_quant="mxfp4",
    ),
}

MODEL_PRESETS["mistral5-nano"] = dataclasses.replace(MODEL_PRESETS["nemochonk-nano"])


# Same trunk dimensions as Flash 1017. The publisher pack uses FP4 experts
# and FP8 projections, and is not a Sushi STQ checkpoint.
MODEL_PRESETS["deepseek-v4.1-1214"] = dataclasses.replace(
    MODEL_PRESETS["deepseek-v4.1-1017"],
    model_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
    min_safe_boundary=39,
)


def parse_lora_layers(text: str) -> list[int]:
    """Absolute zero-based layer IDs, e.g. 18,20-22."""
    layers = set()
    for item in text.split(","):
        if not re.fullmatch(r"[0-9]{1,4}(?:-[0-9]{1,4})?", item):
            raise ValueError("Use layer IDs or inclusive ranges like 18,20-22")
        parts = item.split("-")
        first, last = int(parts[0]), int(parts[-1])
        ids = range(first, last + 1)
        if first > last or not layers.isdisjoint(ids):
            raise ValueError("Use increasing ranges without repeated layers")
        layers.update(ids)
    return sorted(layers)


MISTRAL5_ATTENTION_LORA_TARGETS: list[str] = [
    "wq",
    "wk",
    "wv",
    "wo",
    "wo_gate",
    "w_beta",
    "w_decay",
]
MISTRAL5_MLP_LORA_TARGETS: list[str] = [
    "w1",
    "w2",
    "shared_experts.w1",
    "shared_experts.w2",
    "routed_expert_down_proj",
    "routed_expert_up_proj",
]

QWEN4_MODEL_TYPES: tuple[str, ...] = (
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
)

QWEN4_SUSHI_LORA_TARGETS: frozenset[str] = frozenset(
    {
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "linear_attn.out_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate",
        "mlp.shared_expert_gate",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    }
)

MISTRAL5_SUSHI_LORA_TARGETS: frozenset[str] = frozenset(
    {
        "attention.in_proj",
        "attention.qkv_proj",
        "attention.wq",
        "attention.wk",
        "attention.wv",
        "attention.wo",
        "attention.wo_gate",
        "attention.w_beta",
        "attention.w_decay",
        "attention.indexer.wq_b",
        "attention.indexer.wk",
        "attention.indexer.weights_proj",
        "indexer.wq_b",
        "indexer.wk",
        "indexer.weights_proj",
        "ffn.ffn.w1",
        "ffn.ffn.w2",
        "feed_forward.w1",
        "feed_forward.w2",
        "gate",
        "ffn.gate",
        "moe.gate",
        "routed_expert_down_proj",
        "ffn.routed_expert_down_proj",
        "moe.routed_expert_down_proj",
        "routed_expert_up_proj",
        "ffn.routed_expert_up_proj",
        "moe.routed_expert_up_proj",
        "shared_experts.w1",
        "shared_experts.w2",
        "ffn.shared_experts.w1",
        "ffn.shared_experts.w2",
        "moe.shared_experts.w1",
        "moe.shared_experts.w2",
        "feed_forward.shared_experts.w1",
        "feed_forward.shared_experts.w2",
        "in_proj",
        "qkv_proj",
        "wq",
        "wk",
        "wv",
        "wo",
        "wo_gate",
        "w_beta",
        "w_decay",
        "wq_b",
        "weights_proj",
        "w1",
        "w2",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "all",
        "*",
        "output",
        "lm_head",
        "mtp_linear",
    }
)

COOLER_TRUNK_SUSHI_LORA_TARGETS: frozenset[str] = frozenset(
    QWEN4_SUSHI_LORA_TARGETS
    | {
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "lm_head",
    }
)


def text_model_type(raw: dict[str, Any], *, default: str = "") -> str:
    """The text tower, not its multimodal wrapper, determines the native renderer and adapter."""
    text = raw.get("text_config") or {}
    return str(text.get("model_type") or raw.get("model_type") or default).strip().lower()


def is_mistral5_params(raw: dict[str, Any]) -> bool:
    return any(key in raw for key in ("sushi_mistral5_pack", "hybrid_layer_pattern", "gdp"))


def local_text_config(model_dir: Path) -> tuple[str, dict[str, Any] | None]:
    """Read text metadata with the same consolidated-pack precedence as backend selection."""
    params_path = model_dir / "params.json"
    config_path = model_dir / "config.json"
    if params_path.is_file():
        params = json.loads(params_path.read_text())
        if is_mistral5_params(params) or not config_path.is_file():
            params.setdefault("vocab_size", MODEL_PRESETS["nemochonk-nano"].vocab_size)
            return "mistral5", params
    if config_path.is_file():
        raw = json.loads(config_path.read_text())
        return text_model_type(raw), raw
    return "", None


def sushi_lora_targets(model_type: str) -> frozenset[str]:
    """Keep export and verification on the same architecture-specific projection set."""
    kind = model_type.strip().lower()
    if kind in QWEN4_MODEL_TYPES or kind.startswith("qwen4"):
        return QWEN4_SUSHI_LORA_TARGETS
    if kind.startswith("mistral5"):
        return MISTRAL5_SUSHI_LORA_TARGETS
    return COOLER_TRUNK_SUSHI_LORA_TARGETS


def sushi_lora_capability(
    model_type: str, targets: list[str], *, rank: int, objective: str, train_full_suffix: bool, has_loop: bool,
) -> tuple[bool, list[str]]:
    """Check the regular wide1 adapter contract; DeepSeek V4 has a separate native export."""
    kind = model_type.strip().lower()
    allowed = sushi_lora_targets(kind)
    unsupported = sorted(t for t in targets if t not in allowed)
    compatible = bool(
        kind and not kind.startswith("deepseek_v4")
        and objective != "looped_sft" and not has_loop and not train_full_suffix
        and 1 <= rank <= 128 and targets and not unsupported
    )
    return compatible, unsupported


def build_sushi_lora_metadata(
    *,
    base_model: str,
    boundary_layer: int,
    rank: int,
    alpha: float,
    scale: float,
    adapter_layers: list[int],
    is_restricted_layers: bool,
    targets: list[str],
    sushi_safetensors_path: Path,
    model_type: str,
    objective: str,
    train_full_suffix: bool,
    has_loop: bool,
) -> dict[str, Any]:
    """Build `sushi_adapter/adapter_config.json` with architecture-specific `--lora` checks."""
    import hashlib

    sorted_targets = sorted(set(targets))
    sorted_layers = sorted(set(adapter_layers))
    mt_norm = (model_type or "").strip().lower()
    compatible, unsupported = sushi_lora_capability(
        mt_norm, sorted_targets, rank=rank, objective=objective,
        train_full_suffix=train_full_suffix, has_loop=has_loop,
    )
    has_sf = sushi_safetensors_path.is_file()
    sha256_hex = (
        hashlib.sha256(sushi_safetensors_path.read_bytes()).hexdigest() if has_sf else None
    )
    return {
        "format": "layerstream-sushi-wide1",
        "base_model": base_model,
        "boundary_layer": boundary_layer,
        "rank": rank,
        "alpha": alpha,
        "scale": scale,
        "lora_round": ("trainer" if mt_norm.startswith("mistral5") else "sushi"),
        "weight_dtype": "float32",
        "adapter_sha256": sha256_hex,
        "adapter_layers": sorted_layers,
        "targets": sorted_targets,
        "sushi_compatible": has_sf and compatible,
        "unsupported_sushi_targets": unsupported,
        **({"lora_layers": sorted_layers} if is_restricted_layers else {}),
    }


def compute_mistral5_min_safe_boundary(sharing: str | None, num_layers: int) -> int:
    """Return smallest boundary `K` such that no suffix sublayer `>= K` consumes a prefix DSA KV.

    In `params.json` (`mistral5_config.zig:applySharing`), `dsa.sharing` lists one comma-separated
    mode (`off`, `full`, or `shared`) per sublayer:
    - `full` computes its own `wq, wk, wv` and `indexer` from the 3 wide residual streams.
    - `shared` reuses the DSA KV/index from the most recent `full` provider.
    When `shared` never appears (as in NemoChonk-Nano where all 8 `*` sublayers are `full`),
    every boundary `0 .. num_layers-1` is self-contained (`0`).
    """
    if not sharing or num_layers <= 1:
        return 0
    modes = [m.strip() for m in sharing.split(",") if m.strip()]
    last_shared = -1
    for idx, mode in enumerate(modes[:num_layers]):
        if mode == "shared":
            last_shared = idx
    if last_shared < 0:
        return 0
    return min(max(0, num_layers - 1), last_shared + 1)


def parse_span_shares(spec: str) -> tuple[float, float, float]:
    """Parse Fixed-Share Span Loss specification `'think,think_end,code'`, e.g. `'0.45,0.05,0.50'`."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("span_shares must be a comma-separated triple like '0.45,0.05,0.50'")
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"span_shares requires 3 comma-separated weights (think,[/THINK],code), got {spec!r}")
    try:
        vals = tuple(float(x) for x in parts)
    except ValueError as exc:
        raise ValueError(f"Invalid float in span_shares {spec!r}") from exc
    total = sum(vals)
    if not math.isfinite(total) or total <= 0.0 or any(v < 0.0 for v in vals):
        raise ValueError(f"span_shares needs non-negative finite weights with a finite positive sum, got {spec!r}")
    return (vals[0], vals[1], vals[2])


def lora_targets(model_type: str, sites: str) -> list[str]:
    """Map a named override to projections before any expensive cache build."""
    if model_type.startswith("deepseek"):
        raise ValueError("DeepSeek uses fixed wq_a and wo_b sites. Omit --lora-sites.")
    if model_type == "mistral5" or model_type.startswith("mistral5"):
        if sites == "attention":
            return list(MISTRAL5_ATTENTION_LORA_TARGETS)
        if sites == "mlp":
            return list(MISTRAL5_MLP_LORA_TARGETS)
        if sites in ("all", "default"):
            return list(MISTRAL5_ATTENTION_LORA_TARGETS) + list(MISTRAL5_MLP_LORA_TARGETS)
        raise ValueError(f"Unsupported Mistral 5 LoRA sites: {sites}")
    if sites == "attention":
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    if sites == "mlp":
        if model_type.startswith("inkling"):
            raise ValueError("Inkling supports attention adapters only.")
        return ["gate_proj", "up_proj", "down_proj"]
    raise ValueError(f"Unsupported LoRA sites: {sites}")


def supports_direct_answers(model_type: str) -> bool:
    return model_type.startswith(("qwen4", "inkling2_loop")) or model_type in {"llama", "qwen2"}


def _resolve_mistral5_params_spec(model_dir: Path, raw: dict[str, Any]) -> ModelSpec:
    """Build an exact `ModelSpec(model_type='mistral5')` from a consolidated `params.json`."""
    pattern = str(raw.get("hybrid_layer_pattern") or "")
    num_layers = int(raw.get("n_layers") or len(pattern) or 72)
    hidden = int(raw.get("dim", 3072))
    inter = int(raw.get("hidden_dim", hidden * 4))
    vocab = int(raw.get("vocab_size", MODEL_PRESETS["nemochonk-nano"].vocab_size))
    heads = int(raw.get("n_heads", 16))
    kv_heads = int(raw.get("n_kv_heads", 1))
    head_dim = int(raw.get("head_dim", hidden // max(1, heads)))

    moe = raw.get("moe") or {}
    n_exp = int(moe.get("num_experts", 0) or 0)
    top_k = int(moe.get("num_experts_per_tok", 0) or 0)
    exp_inter = int(moe.get("expert_hidden_dim", inter) or inter)
    latent_dim = int(moe.get("expert_latent_dim", hidden) or hidden)
    n_shared = int(moe.get("num_shared_experts", 1) or 1)

    wide = ((raw.get("residual") or {}).get("wide_residual")) or {}
    hc_streams = int(wide.get("num_residuals", 3) or 3)

    gdp = raw.get("gdp") or {}
    n_qk_heads = int(gdp.get("n_qk_heads", 24))
    n_v_heads = int(gdp.get("n_v_heads", 24))
    qk_head_dim = int(gdp.get("qk_head_dim", 128))
    v_head_dim = int(gdp.get("v_head_dim", 64))
    num_hh = int(gdp.get("num_householder", 3))
    conv_k = int(gdp.get("conv_kernel_size", 4))

    dsa = raw.get("dsa") or {}
    dsa_heads = int(dsa.get("n_heads", 4))
    dsa_head_dim = int(dsa.get("head_dim", 128))
    min_safe_boundary = compute_mistral5_min_safe_boundary(dsa.get("sharing"), num_layers)

    pack = raw.get("sushi_mistral5_pack") or {}
    native_quant: str | None = None
    if pack.get("expert_format") == "mxfp4" or moe.get("experts_fake_quant") == "mxfp4":
        native_quant = "mxfp4"
    elif (raw.get("quantization") or {}).get("qformat_weight") in ("fp8_e4m3", "fp8"):
        native_quant = "fp8"

    if pattern and len(pattern) == num_layers:
        n_gdp = pattern.count("M")
        n_dsa = pattern.count("*")
        n_dense = pattern.count("-")
        n_moe = pattern.count("E")
    else:
        n_gdp = int(round(num_layers * (32.0 / 72.0)))
        n_dsa = int(round(num_layers * (8.0 / 72.0)))
        n_dense = 4 if n_exp > 1 else num_layers // 2
        n_moe = max(0, (num_layers - n_gdp - n_dsa - n_dense)) if n_exp > 1 else 0

    qk_dim = n_qk_heads * qk_head_dim
    v_dim = n_v_heads * v_head_dim
    gdp_in_rows = qk_dim + qk_dim * num_hh + v_dim * num_hh + v_dim + n_v_heads + n_v_heads * num_hh
    gdp_params = float(hidden) * (gdp_in_rows + v_dim) + float(qk_dim + qk_dim * num_hh + v_dim * num_hh) * conv_k

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    dsa_params = float(hidden) * (2.0 * q_dim + 2.0 * kv_dim + dsa_heads * dsa_head_dim + dsa_head_dim + dsa_heads)

    # Mistral 5 uses 2-matrix squared-ReLU FFNs (w1, w2) and latent MoE experts [expert_hidden_dim, latent_dim].
    dense_params = 2.0 * hidden * inter
    if n_exp > 1:
        routed_all = float(n_exp) * 2.0 * latent_dim * exp_inter
        routed_act = float(max(1, top_k)) * 2.0 * latent_dim * exp_inter
        moe_shared = (
            float(n_shared) * 2.0 * hidden * exp_inter
            + 2.0 * hidden * latent_dim
            + float(hidden) * n_exp
        )
        moe_total_per = routed_all + moe_shared
        moe_active_per = routed_act + moe_shared
    else:
        moe_total_per = dense_params
        moe_active_per = dense_params

    embed_and_head = 2.0 * vocab * hidden
    trunk_total = n_gdp * gdp_params + n_dsa * dsa_params + n_dense * dense_params + n_moe * moe_total_per
    trunk_active = n_gdp * gdp_params + n_dsa * dsa_params + n_dense * dense_params + n_moe * moe_active_per
    total_b = (trunk_total + embed_and_head) / 1e9
    active_b = (trunk_active + float(vocab) * hidden) / 1e9

    return ModelSpec(
        model_id=str(model_dir),
        model_type="mistral5",
        num_layers=num_layers,
        hidden_size=hidden,
        intermediate_size=inter,
        vocab_size=vocab,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        total_params_b=round(max(0.0001, total_b), 1),
        active_params_b=round(max(0.0001, active_b), 1),
        num_experts=n_exp,
        num_experts_per_tok=top_k,
        expert_intermediate_size=exp_inter,
        hc_streams=hc_streams,
        min_safe_boundary=min_safe_boundary,
        recommended_freeze_tail=2 if num_layers >= 8 else 0,
        native_quant=native_quant,
    )


def resolve_model_spec(model_path_or_id: str) -> ModelSpec:
    """Inspect a local model folder, preset key, or HF-style ID and return a normalized ModelSpec."""
    p = Path(model_path_or_id).expanduser()
    params_path = p / "params.json"
    if params_path.is_file():
        raw_params = json.loads(params_path.read_text())
        if is_mistral5_params(raw_params):
            return _resolve_mistral5_params_spec(p, raw_params)

    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        key = model_path_or_id.strip().lower()
        for preset_key, spec in MODEL_PRESETS.items():
            if key == preset_key or key == spec.model_id.lower():
                return dataclasses.replace(spec, model_id=model_path_or_id)
        if "nemochonk" in key or "mistral5" in key or "mistral-5" in key:
            return dataclasses.replace(MODEL_PRESETS["nemochonk-nano"], model_id=model_path_or_id)
        if "qwen4-35b-a3b" in key and "stq" in key and "4bpw" in key:
            return dataclasses.replace(
                MODEL_PRESETS["qwen4-35b-a3b"], model_id=model_path_or_id, native_quant="stq_4",
            )
        if "inkling-2-small" in key:
            return dataclasses.replace(
                MODEL_PRESETS["inkling-2-small"], model_id=model_path_or_id,
                native_quant="mlx_affine4" if "oq4e" in key else "nvfp4",
            )
        if "deepseek-v4" in key or "deepseek_v4" in key or "dsv41" in key:
            base = (
                MODEL_PRESETS["deepseek-v4.1-stq-1.75bpw"]
                if "stq" in key or "1.75" in key
                else MODEL_PRESETS["deepseek-v4.1-1214" if "1214" in key else "deepseek-v4.1-1017"]
            )
            native_q = "exl3" if "exl3" in key else ("gsq_rco" if "rco" in key else base.native_quant)
            if "2.7bpw" in key and "stq" in key:
                native_q = "stq_270"
            return dataclasses.replace(base, model_id=model_path_or_id, native_quant=native_q)
        if "qwen3.8" in key and "next" in key:
            return dataclasses.replace(MODEL_PRESETS["qwen3.8-flash-next"], model_id=model_path_or_id)

    if cfg_path.is_file():
        raw = json.loads(cfg_path.read_text())
        cfg = raw.get("text_config") or raw
        m_type = text_model_type(raw, default="llama")
        num_layers = int(cfg.get("num_hidden_layers", cfg.get("n_layer", 32)))
        hidden = int(cfg.get("hidden_size", cfg.get("n_embd", 4096)))
        inter = int(cfg.get("intermediate_size", hidden * 4))
        vocab = int(cfg.get("vocab_size", 32000))
        heads = int(cfg.get("num_attention_heads", cfg.get("n_head", 32)))
        kv_heads = int(cfg.get("num_key_value_heads", heads))
        n_exp = int(
            cfg.get("n_routed_experts", cfg.get("num_experts", cfg.get("num_local_experts", 0)))
            or 0
        )
        top_k = int(cfg.get("num_experts_per_tok", 0) or 0)
        exp_inter = int(cfg.get("moe_intermediate_size", inter))
        shared_inter = int(
            cfg.get("shared_expert_intermediate_size", cfg.get("intermediate_size", 0)) or 0
        )
        hc_streams = int(cfg.get("hc_mult", cfg.get("hc_count", cfg.get("num_streams", 1))) or 1)

        # Estimate total parameter count accurately from index or dimensions
        idx_path = p / "model.safetensors.index.json"
        native_quant = None
        q_cfg = raw.get("quantization", raw.get("quantization_config", {})) or {}
        if isinstance(q_cfg, dict):
            q_method = str(q_cfg.get("quant_method", "")).lower()
            if q_method == "rco" or "per_layer_bits" in q_cfg:
                native_quant = "gsq_rco"
            elif q_method in ("fp8", "f8_e4m3", "compressed-tensors-fp8"):
                native_quant = "fp8"
            elif q_cfg.get("bits") == 4 or q_method == "mxfp4":
                native_quant = "mxfp4" if (q_cfg.get("mode") == "mxfp4" or q_method == "mxfp4") else "nf4"
            elif q_cfg.get("bits") == 8:
                native_quant = "int8"

        if raw.get("expert_quant", {}).get("format") == "stq" and m_type.startswith("qwen4"):
            native_quant = "stq_4"
        elif q_cfg.get("mode") == "affine" and q_cfg.get("bits") == 4 and m_type.startswith("qwen4"):
            native_quant = "mlx_affine4"
        elif (p / "stq_pack.json").is_file():
            native_quant = "stq_175"
        elif (p / "exl3_config.json").is_file():
            native_quant = "exl3"

        attn_params = 4.0 * hidden * hidden
        if n_exp > 1:
            ffn_params = float(n_exp) * 3.0 * hidden * exp_inter + 3.0 * hidden * shared_inter
            active_ffn = float(max(1, top_k)) * 3.0 * hidden * exp_inter + 3.0 * hidden * shared_inter
        else:
            ffn_params = 3.0 * hidden * inter
            active_ffn = ffn_params
        embed_params = 2.0 * vocab * hidden
        total_b = (num_layers * (attn_params + ffn_params) + embed_params) / 1e9
        active_b = (num_layers * (attn_params + active_ffn) + embed_params) / 1e9

        offload_lookup_gb = 0.0
        min_safe_boundary = 0
        rec_freeze_tail = 0
        if m_type.startswith("inkling2_loop"):
            native_quant = "nvfp4"
            min_safe_boundary, hc_streams = 18, 4
        if m_type in ("inkling2", "inkling2_text"):
            # Inkling 2 Small is a 48-layer non-recurrent model. Only the last
            # block is trainable. Every sixth layer appends a residual state.
            min_safe_boundary = 47
            hc_streams = 9
            if q_cfg.get("mode") == "affine":
                native_quant = "mlx_affine4"
            elif q_cfg.get("quant_algo") == "NVFP4" or (p / "hf_quant_config.json").is_file():
                native_quant = "nvfp4"
        if m_type.startswith("deepseek_v41") and (
            q_cfg.get("expert_dtype") == "fp4" or "omlx_deepseek_v41" in raw
        ):
            native_quant = "mxfp4"
            offload_lookup_gb = 196.6
            min_safe_boundary = 39
        if m_type.startswith("deepseek_v41") and raw.get("expert_quant", {}).get("format") == "stq":
            eq_k = float(raw.get("expert_quant", {}).get("k", 0) or 0)
            native_quant = "stq_270" if ("2.7bpw" in p.name.lower() or eq_k >= 3.0) else "stq_175"
            offload_lookup_gb = 202.76
            min_safe_boundary = 39
        ple_ids = [int(x) for x in (cfg.get("ple_layer_ids") or [])]
        if ple_ids:
            ng_heads = max(1, (int(cfg.get("ngram_size", 3)) - 1) * int(cfg.get("heads_per_ngram", 8)))
            ng_base = int(cfg.get("ngram_vocab_size_base", 0) or 0)
            ple_dim = int(cfg.get("ple_embed_dim", hidden) or hidden)
            if ng_base > 0:
                bytes_per_elem = 0.5625 if native_quant in ("nf4", "mxfp4", "mlx_affine4") else 2.0
                if native_quant == "fp8":
                    bytes_per_elem = 1.0
                offload_lookup_gb = round((len(ple_ids) * ng_heads * ng_base * (ple_dim // ng_heads) * bytes_per_elem) / 1e9, 2)
            min_safe_boundary = max(min_safe_boundary, max(ple_ids), 12 if num_layers >= 32 else max(ple_ids))
        if m_type in QWEN4_MODEL_TYPES and num_layers >= 32:
            rec_freeze_tail = 4

        if idx_path.is_file():
            idx = json.loads(idx_path.read_text())
            total_bytes = idx.get("metadata", {}).get("total_size")
            if total_bytes and not native_quant and total_b > 0:
                obs_bpw = (float(total_bytes) * 8.0) / (total_b * 1e9)
                if obs_bpw < 2.2:
                    native_quant = "stq_175"
                elif obs_bpw < 3.4:
                    native_quant = "exl3"
                elif obs_bpw < 5.2:
                    native_quant = "mxfp4"

        return ModelSpec(
            model_id=str(p),
            model_type=m_type,
            num_layers=num_layers,
            hidden_size=hidden,
            intermediate_size=shared_inter if (n_exp > 1 and shared_inter > 0) else inter,
            vocab_size=vocab,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            total_params_b=round(max(0.0001, total_b), 4),
            active_params_b=round(max(0.0001, active_b), 4),
            num_experts=n_exp,
            num_experts_per_tok=top_k,
            expert_intermediate_size=exp_inter,
            hc_streams=hc_streams,
            offload_lookup_gb=offload_lookup_gb,
            min_safe_boundary=min_safe_boundary,
            recommended_freeze_tail=rec_freeze_tail,
            native_quant=native_quant,
        )

    return _heuristic_unrecognized_model_spec(model_path_or_id, is_local_dir=p.is_dir())


def _heuristic_unrecognized_model_spec(model_path_or_id: str, *, is_local_dir: bool = False) -> ModelSpec:
    """Best-effort size/family estimate for unknown HF repo IDs, always marked `resolved=False`."""
    if is_local_dir:
        return ModelSpec(model_id=model_path_or_id, resolved=False)
    key = model_path_or_id.strip().lower()
    m_type = "llama"
    vocab = 128256
    if "qwen4" in key:
        m_type, vocab = "qwen4_moe" if "moe" in key or "-a" in key else "qwen4", 248320
    elif "qwen3" in key:
        m_type, vocab = "qwen3_moe" if "moe" in key or "-a" in key else "qwen3", 151936
    elif "qwen2" in key or "qwen" in key:
        m_type, vocab = "qwen2", 151936
    elif "gemma" in key:
        m_type, vocab = "gemma3", 262144
    elif "mistral" in key or "mixtral" in key:
        m_type, vocab = "mistral", 131072
    elif "inkling" in key:
        m_type, vocab = "inkling", 131072

    size_match = re.search(r"(?<![a-z0-9])(\d+(?:\.\d+)?)b(?![a-z0-9])", key)
    active_match = re.search(r"-a(\d+(?:\.\d+)?)b(?![a-z0-9])", key)
    total_b = float(size_match.group(1)) if size_match else 8.0
    active_b = float(active_match.group(1)) if active_match else total_b
    if total_b <= 1.0:
        layers, hidden, heads, kv = 24, 1024, 16, 4
    elif total_b <= 2.5:
        layers, hidden, heads, kv = 28, 1536, 16, 4
    elif total_b <= 4.5:
        layers, hidden, heads, kv = 36, 2048, 16, 4
    elif total_b <= 10.0:
        layers, hidden, heads, kv = 32, 4096, 32, 8
    elif total_b <= 20.0:
        layers, hidden, heads, kv = 48, 5120, 40, 8
    elif total_b <= 40.0:
        layers, hidden, heads, kv = 64, 5120, 64, 8
    elif total_b <= 90.0:
        layers, hidden, heads, kv = 80, 8192, 64, 8
    else:
        layers, hidden, heads, kv = 96, 12288, 96, 8
    native_q: str | None = None
    if "4bit" in key or "nf4" in key:
        native_q = "nf4"
    elif "fp8" in key:
        native_q = "fp8"
    elif "mxfp4" in key:
        native_q = "mxfp4"
    return ModelSpec(
        model_id=model_path_or_id,
        model_type=m_type,
        num_layers=layers,
        hidden_size=hidden,
        intermediate_size=int(hidden * 3.5),
        vocab_size=vocab,
        num_attention_heads=heads,
        num_key_value_heads=kv,
        total_params_b=total_b,
        active_params_b=min(total_b, active_b),
        num_experts=64 if active_b < total_b else 0,
        num_experts_per_tok=8 if active_b < total_b else 0,
        native_quant=native_q,
        resolved=False,
    )


@dataclass
class CacheConfig:
    """Space-efficient frozen-prefix pre-caching configuration."""

    cache_dir: str | None = None  # Defaults to shared content-addressed <workspace>/caches/<binding>
    cache_dtype: str = "fp8"      # 'fp8' (1.06 B/elem), 'int4' (0.625 B/elem), or 'bf16' (2.0 B/elem)
    group_size: int = 32          # Block quantization group size along hidden dimension
    stem_ram_cache_gb: float | None = None  # None = auto-size safe L1 Host-RAM LRU (StemHostCache)
    disk_quota_gb: float = 256.0  # Maximum on-disk boundary cache budget
    purge_prefix_shards: bool = False  # Delete downloaded frozen prefix shards once cached
    evict_os_page_cache: bool = True   # Advise POSIX_FADV_DONTNEED after reading frozen shards
    pack_shard_max_mb: int = 512       # Single-file mmap pack rollover threshold


@dataclass
class EvalConfig:
    """Pluggable multi-engine evaluation configuration."""

    engine: str = "builtin"  # builtin | sushi | vllm | llamacpp | openai_http | lm_eval | custom_cmd
    eval_every_steps: int = 25
    max_eval_samples: int = 32
    compare_generations: bool = False  # Instant pre-cached NLL/state_gain by default; opt-in --gen-compare
    generate_bank: bool = False  # Direct greedy answers for every selected validation prompt
    compare_prompts: list[str] = field(default_factory=list)
    max_new_tokens: int = 256
    temperature: float = 0.0
    server_model: str | None = None
    prompt_file: str | None = None
    server_url: str | None = None  # e.g. http://127.0.0.1:8000/v1 for vLLM / Sushi / llama.cpp
    lm_eval_tasks: list[str] = field(default_factory=list)  # e.g. ["gsm8k", "mmlu_redux"]
    custom_command: str | None = None  # Supports {model}, {adapter}, {project}, {out}
    loop_eval_depths: list[int] = field(default_factory=lambda: [1, 2])


def validate_optimizer_value(name: str, value: float, *, positive: bool = False) -> None:
    # Optimizer scalars are cast to float32 on device, even with FP64 Python inputs.
    if (type(value) not in (int, float) or not 0 <= value <= 3.4028234663852886e38
            or (positive and value < 2.0**-149)):
        requirement = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a finite {requirement} float32 value")


@dataclass
class RunConfig:
    """Complete LayerStream training & evaluation run specification."""

    model: str
    data: str
    output_dir: str
    val_data: str | None = None

    # Execution & hardware targeting
    backend: str = "auto"            # auto | mlx | torch
    target_memory_gb: float | None = None  # Optional override (e.g. simulate 64 or 128 GB budget)
    reserve_memory_gb: float | None = None  # OS / system safety reserve

    # Layer-streaming & quantization
    boundary_layer: int | None = None  # None = auto-planned to fit memory comfortably
    pin_suffix_layers: int | None = None  # None = auto (all resident if fits, else two-tier stream)
    stq_resident_gb: float = 0.0  # Optional GiB cap for decoded frozen Qwen4 suffix matrices.
    quant_mode: str = "auto"         # auto | stq_175 | stq_270 | exl3 | gsq_rco | mxfp4 | nf4 | bf16
    rco_target_bpw: float = 2.25     # Target average bits/weight when using GSQ-RCO allocator

    # Training objective & adapter geometry
    objective: str = "sft"           # sft | looped_sft | dpo
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_layers: list[int] | None = None  # Absolute IDs. Other suffix layers still run frozen.
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
    )
    freeze_readout_layers: int = 0   # Freeze top N layers beneath lm_head (e.g. 2 for looped coda)
    train_full_suffix: bool = False  # If True, unfreeze suffix layers instead of LoRA (LISA-style)

    # Looped-depth & cross-repo optimizations (DeepSeek v4.1 / Flash-Next SFT-v2 / Qwen4-35B)
    loop_core_span: str | None = None  # e.g. "24-35" on DeepSeek-V4.1 or "12-27" on Qwen4-35B
    min_train_passes: int = 2
    max_train_passes: int = 3
    t2_prob: float = 0.50            # Remaining mass is uniform across T=3..max_train_passes.
    kl_weight: float = 0.2
    kl_topk: int = 64
    sft_kl_weight: float = 0.0       # Frozen-Stock Top-K+Tail KL anchor weight for standard SFT (0.0 = disabled)
    sft_kl_topk: int = 64            # Top-K Stock logits cached per supervised token when sft_kl_weight > 0
    gate_lr_mult: float = 15.0
    freeze_lora_steps: int = 0       # Phase-A Open-Channel: freeze LoRA for steps 1..N while gates open
    delta_rms_match: bool = True     # RMS-match entry delta gated by tanh(gm)
    anchor_dropout: float = 0.0      # Probability of forced carry per T>=2 micro-batch
    partial_anchor_dropout: bool = True  # Force carry on 50% token span so gs retains direct gradient
    prog_margin_w: float = 0.0       # Sequence-Mean Dual Progressive Margin weight (OPSD/v4.1)
    prog_margin_d1: float = 0.05     # Target NLL margin below T=1 stock reference
    prog_margin_prev: float = 0.025  # Target NLL margin below pass T-1 when T>=3
    ret_frac: float = 0.0            # Independent-cursor retention draw fraction
    pass_tokens: int = 24576         # Dynamic token-budget micro-batch cap (0 = disabled)
    pack_bfd: bool = False           # O(1) 3-level bitset Best-Fit-Decreasing micro-batch packing
    long_row_tokens: int = 24576     # Cap rows longer than this to long_row_max_passes
    long_row_max_passes: int = 2
    per_doc_ce: str = "mean"         # 'mean' | 'sqrt' (Flash-Next SFT-v2.1 sqrt doc-weighting)
    span_shares: str | None = None   # Optional Fixed-Share Span Loss e.g. '0.45,0.05,0.50' (think,[/THINK],code)
    export_sushi_fold: bool = False  # Fold LoRA directly into Sushi pack under export_dir / 'sushi_folded_pack'
    cache_only: bool = False
    require_cache: bool = False
    warmstart_from: str | None = None  # Donor checkpoint path (logs exact copied/skipped tensors)

    # DPO specific (when objective == 'dpo')
    dpo_beta: float = 0.1
    dpo_norm: str = "sum"
    dpo_nll_weight: float = 0.0
    dpo_ref_source: str = "stock"

    # Optimization & memory-bounded loss
    steps: int = 100
    batch_size: int = 1
    grad_accum_steps: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    max_seq_len: int = 4096
    ce_chunk_tokens: int = 256       # Cut/Chunked Cross-Entropy window (<128 MB logit memory)
    grad_checkpoint: bool = True
    seed: int = 42

    # Zero-extra-forward-pass LoRA Eigen-SWA & Rank-Gauge Symmetry Teleportation
    eigen_swa: bool = False
    eigen_swa_val_gate: bool = True  # Require eigen_swa_val_nll <= raw_val_nll when val split exists
    eigen_swa_tau: float | None = None  # None = auto max(3.0, min(120.0, 0.08 * steps))
    eigen_swa_start_frac: float = 0.70
    eigen_swa_lam_min: float = -0.2
    eigen_swa_lam_max: float = 1.0
    eigen_swa_procrustes: bool = True
    eigen_swa_restore_rms: bool = False
    rank_teleport: bool = False
    teleport_every_steps: int = 15
    teleport_start_frac: float = 0.20
    teleport_alpha: float = 0.25
    teleport_max_scale: float = 1.5

    # Checkpointing & tracking
    save_every_steps: int = 25
    save_total_limit: int = 3
    early_stopping_patience: int = 0
    phone_gradient: bool = False
    phone_target: str = ""
    native_workspace: str | None = None
    native_model: str = ""
    native_target: str = ""
    deepseek_group_size: int = 1
    deepseek_expert_cache_gb: int | None = None
    deepseek_skip_prompt_experts: bool = False
    native_rows: int = 128
    native_timeout: float = 300
    native_verify: bool = True
    tracker: str = "jsonl"           # jsonl | trackio | wandb

    cache: CacheConfig = field(default_factory=CacheConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def validate_optimizer(self) -> None:
        validate_optimizer_value("learning_rate", self.learning_rate, positive=True)
        validate_optimizer_value("weight_decay", self.weight_decay)
        validate_optimizer_value("max_grad_norm", self.max_grad_norm, positive=True)
        validate_optimizer_value("gate_lr_mult", self.gate_lr_mult)
        validate_optimizer_value("gate learning_rate", self.learning_rate * self.gate_lr_mult)
        validate_optimizer_value("learning_rate * weight_decay", self.learning_rate * self.weight_decay)
        if type(self.warmup_ratio) not in (int, float) or not 0 <= self.warmup_ratio <= 1:
            raise ValueError("warmup_ratio must be a finite number in [0, 1]")
        if type(self.freeze_lora_steps) is not int or self.freeze_lora_steps < 0:
            raise ValueError("freeze_lora_steps must be a nonnegative integer")

    def optimizer_rates(self, step: int, total_steps: int) -> tuple[float, float, float]:
        """Return validated base, LoRA and gate rates before any optimizer state is changed."""
        # Backends also accept mutable configs directly, without RunConfig.load().
        self.validate_optimizer()
        warmup = max(1, int(round(total_steps * self.warmup_ratio)))
        if step <= warmup:
            mult = step / warmup
        else:
            progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
            mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))
        base = self.learning_rate * mult
        gate = base * self.gate_lr_mult
        validate_optimizer_value("effective learning_rate", base)
        validate_optimizer_value("effective gate learning_rate", gate)
        return base, 0.0 if step <= self.freeze_lora_steps else base, gate

    def validate(self) -> None:
        from .loss import DpoScoringSpec

        if self.dpo_norm == "span" and self.span_shares is None:
            self.span_shares = DEFAULT_DPO_SPAN_SHARES
        if self.span_shares is not None and (
            self.dpo_norm != "span" or not isinstance(self.span_shares, str)
        ):
            parse_span_shares(self.span_shares)
        DpoScoringSpec.from_config(self)
        if self.dpo_ref_source == "warmstart":
            if not isinstance(self.warmstart_from, str) or not self.warmstart_from.strip():
                raise ValueError("dpo_ref_source='warmstart' requires warmstart_from")
            if self.train_full_suffix:
                raise ValueError("dpo_ref_source='warmstart' cannot be used with train_full_suffix")
        if self.objective == "dpo":
            spec = resolve_model_spec(self.model)
            if spec.model_type.startswith("deepseek_v41") and (
                spec.native_quant in ("stq_175", "stq_270") or self.quant_mode in ("stq_175", "stq_270")
            ):
                raise ValueError("DPO is unsupported by the native DeepSeek-V4.1 STQ trainer")
        if self.lora_layers is not None:
            layers = self.lora_layers
            if (not isinstance(layers, list) or not layers or
                    any(type(i) is not int or i < 0 for i in layers) or layers != sorted(set(layers))):
                raise ValueError("lora_layers must be a sorted nonempty list of unique layer IDs")
            if (self.backend == "torch" or self.objective != "sft" or self.train_full_suffix
                    or self.freeze_readout_layers or self.native_workspace or self.phone_gradient):
                raise ValueError("Explicit LoRA layers need local MLX LoRA SFT without a frozen readout override")
            if self.boundary_layer is None or layers[0] < self.boundary_layer:
                raise ValueError("Set a boundary layer at or before the first requested LoRA layer")
        if type(self.deepseek_group_size) is not int or not 1 <= self.deepseek_group_size <= 8:
            raise ValueError("DeepSeek group size must be 1–8")
        size = self.deepseek_expert_cache_gb
        if type(self.deepseek_skip_prompt_experts) is not bool:
            raise ValueError("DeepSeek prompt expert skipping must be boolean")
        if size is not None and (type(size) is not int or not 0 <= size <= 8):
            raise ValueError("DeepSeek expert cache must be 0–8 GB")
        if self.native_workspace is not None:
            from .native_hub import name_of
            if not isinstance(self.native_workspace,str) or not self.native_workspace.strip():
                raise ValueError("Use an explicit native broker workspace")
            name_of(self.native_model)
            if (self.objective!="sft" or self.train_full_suffix or self.cache_only or self.lora_dropout
                or self.phone_gradient or self.backend not in ("torch","mlx") or self.warmstart_from):
                raise ValueError("Native sharing needs explicit MLX or torch LoRA SFT, no dropout, warm start or browser tiles")
            if (
                type(self.native_verify) is not bool
                or type(self.native_rows) is not int
                or not 1 <= self.native_rows <= 4096
                or type(self.native_timeout) not in (int, float)
                or not 0 < self.native_timeout <= 86400
                or not isinstance(self.native_target, str)
                or len(self.native_target) > 256
                or (self.backend == "mlx" and self.native_target not in ("", "head", "ane", "ane_head"))
                or (self.backend == "torch" and self.native_target and
                    not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*",self.native_target))
            ):
                raise ValueError("Use valid native settings. MLX shares the head only, Torch shares dense LoRA sites.")
        if type(self.early_stopping_patience) is not int or self.early_stopping_patience < 0:
            raise ValueError("Patience must be a nonnegative number of validations")
        if not isinstance(self.phone_target, str) or len(self.phone_target) > 256:
            raise ValueError("Expected a projection name or path for phone_target")
        if type(self.phone_gradient) is not bool or (
            self.phone_gradient and (
                self.objective != "sft" or self.train_full_suffix or self.cache_only
                or not 1 <= self.lora_rank <= 32 or self.warmstart_from
            )
        ):
            raise ValueError("Browser tiles require LoRA SFT with rank 1–32 and no warm start")
        if self.backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {self.backend!r}")
        if self.objective not in VALID_OBJECTIVES:
            raise ValueError(f"objective must be one of {VALID_OBJECTIVES}, got {self.objective!r}")
        if not 0 <= self.stq_resident_gb < float("inf"):
            raise ValueError("Use a finite nonnegative STQ memory budget")
        if self.stq_resident_gb and (
            self.backend not in ("auto", "mlx") or self.quant_mode not in ("auto", "stq_4")
            or self.train_full_suffix
        ):
            raise ValueError("Decoded weight caching needs frozen Qwen4 STQ matrices on MLX")
        if self.objective == "looped_sft" and (
            type(self.min_train_passes) is not int or type(self.max_train_passes) is not int
            or not 2 <= self.min_train_passes <= self.max_train_passes
            or not 0 <= self.t2_prob <= 1
        ):
            raise ValueError("Use 2 <= min_train_passes <= max_train_passes and a T2 probability between 0 and 1")
        if self.objective == "looped_sft" and (
            not self.eval.loop_eval_depths or any(
                type(d) is not int or d < 1 for d in self.eval.loop_eval_depths
            )
        ):
            raise ValueError("Use positive integer loop evaluation depths")
        if self.quant_mode not in VALID_QUANTS:
            raise ValueError(f"quant_mode must be one of {VALID_QUANTS}, got {self.quant_mode!r}")
        if self.cache.cache_dtype not in VALID_CACHE_DTYPES:
            raise ValueError(
                f"cache_dtype must be one of {VALID_CACHE_DTYPES}, got {self.cache.cache_dtype!r}"
            )
        if self.eval.generate_bank and (
            self.backend not in ("auto", "mlx") or self.train_full_suffix or self.objective != "sft"
            or self.eval.temperature != 0 or self.cache.purge_prefix_shards
            or not supports_direct_answers(resolve_model_spec(self.model).model_type)
        ):
            raise ValueError("Direct answers require Qwen4, Inkling 2 Mini, Qwen2 or Llama MLX LoRA SFT, greedy decoding and retained layers")
        if self.eval.engine not in VALID_EVAL_ENGINES:
            raise ValueError(
                f"eval.engine must be one of {VALID_EVAL_ENGINES}, got {self.eval.engine!r}"
            )
        if self.cache_only and self.require_cache:
            raise ValueError("Choose either cache production or strict cache replay")
        if self.require_cache and not self.cache.cache_dir:
            raise ValueError("--require-cache needs an explicit --cache-dir")
        if self.cache.purge_prefix_shards and Path(self.model).expanduser().exists():
            raise ValueError("Prefix purging requires disposable remote staging. Local model files are protected.")
        self.validate_optimizer()
        for name in ("steps", "batch_size", "grad_accum_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if not self.train_full_suffix:
            if self.objective == "looped_sft":
                if self.lora_rank < 0:
                    raise ValueError("lora_rank must be >= 0 for looped_sft (0 = Qwen4 pure zero-LoRA bridge)")
            elif self.lora_rank < 1:
                raise ValueError("lora_rank must be >= 1 unless train_full_suffix is True or objective='looped_sft'")
        if self.per_doc_ce not in ("mean", "sqrt"):
            raise ValueError(f"per_doc_ce must be 'mean' or 'sqrt', got {self.per_doc_ce!r}")
        if (
            type(self.sft_kl_weight) not in (int, float)
            or not math.isfinite(float(self.sft_kl_weight))
            or not (0.0 <= float(self.sft_kl_weight) <= 10.0)
        ):
            raise ValueError("sft_kl_weight must be a finite number in [0.0, 10.0]")
        if type(self.sft_kl_topk) is not int or not (1 <= int(self.sft_kl_topk) <= 512):
            raise ValueError("sft_kl_topk must be an integer in [1, 512]")
        if float(self.sft_kl_weight) > 0.0:
            if (
                self.objective != "sft"
                or self.backend not in ("auto", "mlx")
                or self.train_full_suffix
                or self.native_workspace is not None
                or self.phone_gradient
            ):
                raise ValueError(
                    "sft_kl_weight > 0 requires MLX LoRA SFT (--objective sft, no --train-full-suffix, "
                    "no --native-workspace, and no --phone-gradient)"
                )
        if type(self.export_sushi_fold) is not bool:
            raise ValueError("export_sushi_fold must be boolean")
        for bfield in (
            "eigen_swa",
            "eigen_swa_val_gate",
            "eigen_swa_procrustes",
            "eigen_swa_restore_rms",
            "rank_teleport",
        ):
            if type(getattr(self, bfield)) is not bool:
                raise ValueError(f"{bfield} must be boolean")
        if self.eigen_swa_tau is not None and (
            type(self.eigen_swa_tau) not in (int, float)
            or not math.isfinite(float(self.eigen_swa_tau))
            or float(self.eigen_swa_tau) <= 1.0
        ):
            raise ValueError("eigen_swa_tau must be None or a finite number > 1.0")
        if (
            type(self.eigen_swa_start_frac) not in (int, float)
            or not (0.0 <= float(self.eigen_swa_start_frac) < 1.0)
        ):
            raise ValueError("eigen_swa_start_frac must satisfy 0.0 <= start_frac < 1.0")
        if (
            type(self.eigen_swa_lam_min) not in (int, float)
            or type(self.eigen_swa_lam_max) not in (int, float)
            or not (-1.0 <= float(self.eigen_swa_lam_min) <= float(self.eigen_swa_lam_max) <= 2.0)
        ):
            raise ValueError("eigen_swa_lam_min/max must satisfy -1.0 <= lam_min <= lam_max <= 2.0")
        if type(self.teleport_every_steps) is not int or self.teleport_every_steps < 1:
            raise ValueError("teleport_every_steps must be an integer >= 1")
        if (
            type(self.teleport_start_frac) not in (int, float)
            or not (0.0 <= float(self.teleport_start_frac) <= 1.0)
        ):
            raise ValueError("teleport_start_frac must satisfy 0.0 <= start_frac <= 1.0")
        if (
            type(self.teleport_alpha) not in (int, float)
            or not (0.0 < float(self.teleport_alpha) <= 1.0)
        ):
            raise ValueError("teleport_alpha must satisfy 0.0 < alpha <= 1.0")
        if (
            type(self.teleport_max_scale) not in (int, float)
            or not (1.0 < float(self.teleport_max_scale) <= 10.0)
        ):
            raise ValueError("teleport_max_scale must satisfy 1.0 < max_scale <= 10.0")
        if self.eigen_swa and self.train_full_suffix:
            raise ValueError(
                "eigen_swa supports LoRA and looped WorkspaceEntry adapters (not train_full_suffix)"
            )
        if self.rank_teleport and (self.train_full_suffix or self.lora_rank < 1):
            raise ValueError("rank_teleport requires positive-rank LoRA adapters (not train_full_suffix or rank=0)")
        if self.train_full_suffix:
            from .backends import resolve_backend_name

            if resolve_backend_name(self.backend) == "torch":
                raise ValueError("Torch cannot checkpoint train_full_suffix; use LoRA instead")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        cfg = cls(**cls._parse_fields(data))
        cfg.validate()
        return cfg

    @classmethod
    def _parse_fields(cls, data: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("RunConfig data must be a mapping/dictionary")
        raw = dict(data)
        cache_raw = raw.pop("cache", None)
        eval_raw = raw.pop("eval", None)
        if cache_raw is not None and not isinstance(cache_raw, dict):
            raise ValueError("RunConfig 'cache' section must be a dictionary")
        if eval_raw is not None and not isinstance(eval_raw, dict):
            raise ValueError("RunConfig 'eval' section must be a dictionary")
        cache_dict = cache_raw or {}
        eval_dict = eval_raw or {}

        run_fields = {f.name for f in dataclasses.fields(cls)} - {"cache", "eval"}
        cache_fields = {f.name for f in dataclasses.fields(CacheConfig)}
        eval_fields = {f.name for f in dataclasses.fields(EvalConfig)}

        unknown: list[str] = [k for k in sorted(raw) if k not in run_fields]
        unknown.extend(f"cache.{k}" for k in sorted(cache_dict) if k not in cache_fields)
        unknown.extend(f"eval.{k}" for k in sorted(eval_dict) if k not in eval_fields)
        if unknown:
            raise ValueError(f"Unknown RunConfig field(s): {', '.join(unknown)}")

        raw["cache"] = CacheConfig(**cache_dict)
        raw["eval"] = EvalConfig(**eval_dict)
        return raw

    def save(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if p.suffix.lower() in (".yaml", ".yml"):
            p.write_text(yaml.safe_dump(payload, sort_keys=False))
        else:
            p.write_text(json.dumps(payload, indent=2))
        return p

    @classmethod
    def load_fields(cls, path: str | Path) -> dict[str, Any]:
        """Check file structure and field names; CLI overrides precede cross-field validation."""
        p = Path(path).expanduser()
        text = p.read_text()
        if p.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return cls._parse_fields(data)

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        cfg = cls(**cls.load_fields(path))
        cfg.validate()
        return cfg
