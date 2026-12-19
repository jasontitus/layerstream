"""Configuration schemas, flagship model presets, and serialization for LayerStream."""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_BACKENDS = ("auto", "mlx", "torch")
VALID_OBJECTIVES = ("sft", "looped_sft", "dpo")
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
}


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


def lora_targets(model_type: str, sites: str) -> list[str]:
    """Map a named override to projections before any expensive cache build."""
    if model_type.startswith("deepseek"):
        raise ValueError("DeepSeek uses fixed wq_a and wo_b sites. Omit --lora-sites.")
    if sites == "attention":
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    if sites == "mlp":
        if model_type.startswith("inkling"):
            raise ValueError("Inkling supports attention adapters only.")
        return ["gate_proj", "up_proj", "down_proj"]
    raise ValueError(f"Unsupported LoRA sites: {sites}")


def supports_direct_answers(model_type: str) -> bool:
    return model_type.startswith(("qwen4", "inkling2_loop")) or model_type in {"llama", "qwen2"}


def resolve_model_spec(model_path_or_id: str) -> ModelSpec:
    """Inspect a local model folder, preset key, or HF-style ID and return a normalized ModelSpec."""
    p = Path(model_path_or_id).expanduser()
    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        key = model_path_or_id.strip().lower()
        for preset_key, spec in MODEL_PRESETS.items():
            if key == preset_key or key == spec.model_id.lower():
                return dataclasses.replace(spec, model_id=model_path_or_id)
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
        cfg = raw.get("text_config", raw)
        m_type = str(cfg.get("model_type", raw.get("model_type", "llama")))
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
        if m_type in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text") and num_layers >= 32:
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

    return ModelSpec(model_id=model_path_or_id)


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
    cache_only: bool = False
    require_cache: bool = False
    warmstart_from: str | None = None  # Donor checkpoint path (logs exact copied/skipped tensors)

    # DPO specific (when objective == 'dpo')
    dpo_beta: float = 0.1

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

    def validate(self) -> None:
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
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1")
        if not self.train_full_suffix:
            if self.objective == "looped_sft":
                if self.lora_rank < 0:
                    raise ValueError("lora_rank must be >= 0 for looped_sft (0 = Qwen4 pure zero-LoRA bridge)")
            elif self.lora_rank < 1:
                raise ValueError("lora_rank must be >= 1 unless train_full_suffix is True or objective='looped_sft'")
        if self.per_doc_ce not in ("mean", "sqrt"):
            raise ValueError(f"per_doc_ce must be 'mean' or 'sqrt', got {self.per_doc_ce!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        raw = dict(data)
        cache_dict = raw.pop("cache", {}) or {}
        eval_dict = raw.pop("eval", {}) or {}
        cfg = cls(
            **{k: v for k, v in raw.items() if k in {f.name for f in dataclasses.fields(cls)}},
            cache=CacheConfig(
                **{
                    k: v
                    for k, v in cache_dict.items()
                    if k in {f.name for f in dataclasses.fields(CacheConfig)}
                }
            ),
            eval=EvalConfig(
                **{
                    k: v
                    for k, v in eval_dict.items()
                    if k in {f.name for f in dataclasses.fields(EvalConfig)}
                }
            ),
        )
        cfg.validate()
        return cfg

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
    def load(cls, path: str | Path) -> "RunConfig":
        p = Path(path).expanduser()
        text = p.read_text()
        if p.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return cls.from_dict(data)
