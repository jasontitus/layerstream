"""Native Apple Silicon MLX + MLX-LM streaming backend (`mlx` + `mlx_lm`).

Builds directly on `mlx_lm.utils._get_classes` across 80+ HuggingFace transformer architectures:
- Streams frozen prefix layers `0..K-1` ONE layer at a time from `.safetensors` shards during
  Phase 1 pre-caching (`mx.eval` + layer drop + `mx.clear_cache()`), keeping peak memory to a single layer!
- Replaces `layers[0..K-1]` and `embed_tokens` with `None` during Phase 2 suffix training so only
  `layers[K..N-1]` + `norm` + `lm_head` occupy Unified Memory.
- Supports hardware-accelerated mixed-bit GSQ-RCO `{2, 3, 4, 6, 8}` `nn.QuantizedLinear` on Metal!
- Exports 100% standard HuggingFace PEFT, MLX-LM, and Sushi STQ adapter bundles.
"""

from __future__ import annotations

import gc
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import ModelSpec, RunConfig, resolve_model_spec
from ..data import TokenizedExample
from ..loss import mlx_chunked_ce_loss, mlx_chunked_supervised_nll_sum
from ..quant_cache import LayerPingPongBuffer, PackedBoundaryCache
from ..quants import TensorSensitivitySpec, classify_tensor_sensitivity, solve_rco_bit_allocation
from ..shards import SafetensorsShardStreamer
from .base import StreamingBackend


def _build_mlx_lora_wrapper():
    import mlx.core as mx
    import mlx.nn as nn

    class MLXLoRALinear(nn.Module):
        """MLX LoRA layer wrapping either `nn.Linear` or mixed-bit `nn.QuantizedLinear`."""

        def __init__(self, base: nn.Module, rank: int = 16, alpha: float = 32.0, seed: int = 42):
            super().__init__()
            self.base = base
            self.base.freeze()
            if isinstance(base, nn.QuantizedLinear):
                out_dims = int(base.weight.shape[0])
                in_dims = (int(base.weight.shape[1]) * 32) // int(base.bits)
            else:
                out_dims, in_dims = int(base.weight.shape[0]), int(base.weight.shape[1])

            self.in_dims = in_dims
            self.out_dims = out_dims
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scale = self.alpha / float(self.rank)
            self.adapter_enabled = True

            rng = np.random.default_rng(int(seed))
            bound = 1.0 / math.sqrt(in_dims)
            a_np = rng.uniform(-bound, bound, size=(in_dims, self.rank)).astype(np.float32)
            self.lora_a = mx.array(a_np)
            self.lora_b = mx.zeros((self.rank, out_dims), dtype=mx.float32)

        def __call__(self, x: mx.array) -> mx.array:
            y = self.base(x)
            if not self.adapter_enabled:
                return y
            delta = ((x.astype(mx.float32) @ self.lora_a) @ self.lora_b) * self.scale
            return y + delta.astype(y.dtype)

    return MLXLoRALinear


class MLXStreamingBackend(StreamingBackend):
    """Apple Silicon Unified Memory layer-streaming trainer powered by MLX & MLX-LM."""

    name = "mlx"

    def __init__(self, model_path_or_id: str, *, evict_page_cache: bool = True, local_cache_dir: str | None = None):
        import mlx.core as mx
        import psutil

        self.mx = mx
        # Tight Metal allocator cache limit on <=32 GB MacBooks (512 MiB) to prevent macOS SSD swap!
        ram_gb = psutil.virtual_memory().total / (1024**3)
        cache_cap = (512 * 1024 * 1024) if ram_gb <= 36.0 else (2 * 1024 * 1024 * 1024)
        try:
            mx.set_cache_limit(cache_cap)
        except Exception:
            pass
        self.streamer = SafetensorsShardStreamer(
            model_path_or_id,
            local_cache_dir=local_cache_dir,
            evict_page_cache=evict_page_cache,
        )
        self.spec: ModelSpec = resolve_model_spec(str(self.streamer.model_dir))
        self.model_cls, self.args_cls = self._resolve_mlx_classes()
        self.model_args = self.args_cls.from_dict(self.streamer.config)
        self.boundary_layer: int = 0
        self.suffix_layers: dict[int, Any] = {}
        self.norm_mod: Any = None
        self.lm_head_mod: Any = None
        self.tie_word_embeddings: bool = bool(
            self.streamer.config.get("tie_word_embeddings", getattr(self.model_args, "tie_word_embeddings", False))
        )
        self.lora_paths: list[tuple[int, str]] = []
        self.optimizer: Any = None
        self.rco_bit_map: dict[str, int] = {}

    def _resolve_mlx_classes(self) -> tuple[Any, Any]:
        from mlx_lm.utils import _get_classes

        return _get_classes(config=self.streamer.config)

    def _make_skeleton(self) -> Any:
        return self.model_cls(self.model_args)

    def _sanitize_weights(self, skeleton: Any, np_tensors: dict[str, np.ndarray]) -> dict[str, Any]:
        mx = self.mx
        mx_dict = {k: mx.array(v, dtype=mx.bfloat16) for k, v in np_tensors.items()}
        if hasattr(skeleton, "sanitize"):
            mx_dict = skeleton.sanitize(mx_dict)
        return mx_dict

    def _load_single_layer(self, layer_idx: int, rco_bits: dict[str, int] | None = None) -> Any:
        import mlx.nn as nn

        mx = self.mx
        skel = self._make_skeleton()
        backbone = skel.model
        layer = backbone.layers[layer_idx]
        # Immediately release all other layers on the temporary skeleton
        backbone.layers = [None] * len(backbone.layers)
        backbone.embed_tokens = None

        raw_np = self.streamer.load_tensors_f32(self.streamer.keys_for_layer(layer_idx))
        sanitized = self._sanitize_weights(skel, raw_np)
        prefix = f"model.layers.{layer_idx}."
        rel_items = [(k[len(prefix) :], v) for k, v in sanitized.items() if k.startswith(prefix)]
        layer.load_weights(rel_items, strict=False)

        if rco_bits:
            # Hardware-accelerated mixed-bit {2, 3, 4, 6, 8} quantization on Apple Metal!
            def _pred(p: str, m: Any) -> dict[str, Any] | bool:
                if not isinstance(m, nn.Linear):
                    return False
                full_w = f"model.layers.{layer_idx}.{p}.weight"
                b = rco_bits.get(full_w)
                if b in (2, 3, 4, 6, 8) and m.weight.shape[-1] % 32 == 0:
                    return {"group_size": 32, "bits": b}
                return False

            nn.quantize(layer, class_predicate=_pred)

        mx.eval(layer.parameters())
        return layer

    def precache_prefix(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        boundary_layer: int,
        *,
        purge_during_stream: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        from mlx_lm.models.base import create_attention_mask

        mx = self.mx
        uncached = {ex.cache_key: ex for ex in examples if not cache.has(ex.cache_key)}
        if not uncached:
            return {"newly_cached": 0, "reused": len(examples), "boundary_layer": boundary_layer, "purged_shards": []}

        work_buf = LayerPingPongBuffer(cache.dir / ".tmp_mlx_pingpong")
        total_stages = boundary_layer + 1
        purged_during: list[str] = []

        try:
            # Stage 0: Stream embed_tokens ONLY -> compute initial hidden states -> free embed_tokens!
            skel = self._make_skeleton()
            emb_mod = skel.model.embed_tokens
            skel.model.layers = []
            emb_np = self.streamer.load_tensors_f32(self.streamer.keys_for_non_layer("embed"))
            san = self._sanitize_weights(skel, emb_np)
            emb_items = [
                (k.removeprefix("model.embed_tokens."), v)
                for k, v in san.items()
                if "embed_tokens" in k
            ]
            emb_mod.load_weights(emb_items, strict=False)
            mx.eval(emb_mod.parameters())

            for ckey, ex in uncached.items():
                ids = mx.array([ex.input_ids], dtype=mx.int32)
                h0 = emb_mod(ids).astype(mx.float32)
                mx.eval(h0)
                work_buf.write(ckey, np.array(h0[0], dtype=np.float32))

            del emb_mod, skel, emb_np, san
            gc.collect()
            mx.clear_cache()
            if purge_during_stream:
                p_emb = self.streamer.purge_prefix_shards(boundary_layer, up_to_layer=-1)
                purged_during.extend(p_emb["purged_shards"])

            if on_progress:
                on_progress(
                    {
                        "phase": "precache",
                        "stage": "embed_tokens",
                        "completed_stages": 1,
                        "total_stages": total_stages,
                        "rows": len(uncached),
                        "active_memory_gb": self.active_memory_gb(),
                    }
                )

            # Stages 1..K: Stream 1 frozen transformer block at a time!
            for lidx in range(boundary_layer):
                layer = self._load_single_layer(lidx)
                for ckey in uncached:
                    h_np = work_buf.read(ckey)
                    h_mx = mx.array(h_np[None, :, :], dtype=mx.bfloat16)
                    mask = create_attention_mask(h_mx)
                    h_out = layer(h_mx, mask, cache=None).astype(mx.float32)
                    mx.eval(h_out)
                    work_buf.write(ckey, np.array(h_out[0], dtype=np.float32))

                del layer
                gc.collect()
                mx.clear_cache()
                if purge_during_stream:
                    p_l = self.streamer.purge_prefix_shards(boundary_layer, up_to_layer=lidx)
                    purged_during.extend(p_l["purged_shards"])

                if on_progress:
                    on_progress(
                        {
                            "phase": "precache",
                            "stage": f"layer_{lidx}",
                            "layer": lidx,
                            "completed_stages": lidx + 2,
                            "total_stages": total_stages,
                            "rows": len(uncached),
                            "active_memory_gb": self.active_memory_gb(),
                        }
                    )

            for ckey in uncached:
                cache.put(ckey, work_buf.read(ckey), flush=False)
            cache.flush_index()
        finally:
            work_buf.cleanup()

        return {
            "newly_cached": len(uncached),
            "reused": len(examples) - len(uncached),
            "boundary_layer": boundary_layer,
            "purged_shards": purged_during,
        }

    def setup_suffix(self, boundary_layer: int, config: RunConfig) -> dict[str, Any]:
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        mx = self.mx
        self.boundary_layer = int(boundary_layer)
        n_layers = self.spec.num_layers
        suffix_ids = list(range(boundary_layer, n_layers))

        self.rco_bit_map = {}
        if config.quant_mode in ("gsq_rco", "nf4", "mxfp4"):
            target_bpw = config.rco_target_bpw if config.quant_mode == "gsq_rco" else 4.25
            specs: list[TensorSensitivitySpec] = []
            for lidx in suffix_ids:
                for k in self.streamer.keys_for_layer(lidx):
                    if not k.endswith(".weight"):
                        continue
                    sens, min_b = classify_tensor_sensitivity(k)
                    if config.quant_mode != "gsq_rco":
                        min_b = 4
                    shard_p = self.streamer.ensure_shard(self.streamer.weight_map[k])
                    hdr, _ = self.streamer._get_header(shard_p)
                    specs.append(
                        TensorSensitivitySpec(
                            name=k,
                            num_params=int(np.prod(hdr[k]["shape"])),
                            sensitivity=sens,
                            min_bits=min_b,
                            max_bits=4 if config.quant_mode != "gsq_rco" else 8,
                        )
                    )
            self.rco_bit_map = solve_rco_bit_allocation(specs, target_bpw=target_bpw).per_tensor_bits

        self.suffix_layers.clear()
        for lidx in suffix_ids:
            layer = self._load_single_layer(lidx, rco_bits=self.rco_bit_map or None)
            layer.freeze()
            self.suffix_layers[lidx] = layer

        # Load norm + lm_head ONLY (0..K-1 never loaded!)
        skel = self._make_skeleton()
        self.norm_mod = skel.model.norm
        norm_np = self.streamer.load_tensors_f32(self.streamer.keys_for_non_layer("norm"))
        norm_san = self._sanitize_weights(skel, norm_np)
        self.norm_mod.load_weights(
            [(k.removeprefix("model.norm."), v) for k, v in norm_san.items() if "norm" in k],
            strict=False,
        )
        self.norm_mod.freeze()

        head_keys = self.streamer.keys_for_non_layer("head")
        if head_keys and hasattr(skel, "lm_head"):
            self.lm_head_mod = skel.lm_head
            head_np = self.streamer.load_tensors_f32(head_keys)
            head_san = self._sanitize_weights(skel, head_np)
            self.lm_head_mod.load_weights(
                [(k.removeprefix("lm_head."), v) for k, v in head_san.items() if "lm_head" in k],
                strict=False,
            )
        else:
            # Tied word embeddings: load embedding matrix into a dedicated frozen Linear head
            emb_np = self.streamer.load_tensors_f32(self.streamer.keys_for_non_layer("embed"))
            first_w = next(iter(emb_np.values()))
            self.lm_head_mod = nn.Linear(first_w.shape[1], first_w.shape[0], bias=False)
            self.lm_head_mod.weight = mx.array(first_w, dtype=mx.bfloat16)
        self.lm_head_mod.freeze()
        del skel
        gc.collect()

        # Attach MLXLoRALinear across trainable suffix layers
        MLXLoRALinear = _build_mlx_lora_wrapper()
        freeze_tail = max(0, int(config.freeze_readout_layers))
        adapt_end = max(boundary_layer + 1, n_layers - freeze_tail)
        targets = set(config.target_modules)
        self.lora_paths.clear()

        for lidx in range(boundary_layer, adapt_end):
            layer = self.suffix_layers[lidx]
            if config.train_full_suffix:
                layer.unfreeze()
                continue
            flat_modules = layer.named_modules()
            idx_counter = 0
            for mpath, mod in flat_modules:
                if not mpath or not isinstance(mod, (nn.Linear, nn.QuantizedLinear)):
                    continue
                leaf = mpath.split(".")[-1]
                if targets and leaf not in targets and "all" not in targets:
                    continue
                parent = layer
                parts = mpath.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
                wrapped = MLXLoRALinear(
                    mod,
                    rank=config.lora_rank,
                    alpha=config.lora_alpha,
                    seed=config.seed + lidx * 97 + idx_counter,
                )
                wrapped.unfreeze(keys=["lora_a", "lora_b"], strict=False)
                last = parts[-1]
                if last.isdigit():
                    parent[int(last)] = wrapped
                else:
                    setattr(parent, last, wrapped)
                self.lora_paths.append((lidx, mpath))
                idx_counter += 1

        # Build suffix container module so `nn.value_and_grad` tracks all suffix parameters cleanly
        class _SuffixContainer(nn.Module):
            def __init__(self, layers_list: list[Any], norm: Any, head: Any):
                super().__init__()
                self.blocks = layers_list
                self.norm = norm
                self.head = head

        self.container = _SuffixContainer(
            [self.suffix_layers[i] for i in suffix_ids], self.norm_mod, self.lm_head_mod
        )
        mx.eval(self.container.parameters())
        self.optimizer = optim.AdamW(
            learning_rate=config.learning_rate, weight_decay=config.weight_decay
        )
        n_trainable = sum(int(v.size) for _, v in tree_flatten(self.container.trainable_parameters()))
        return {
            "backend": "mlx",
            "device": str(mx.default_device()),
            "boundary_layer": boundary_layer,
            "trainable_params": n_trainable,
            "lora_sites": len(self.lora_paths),
            "rco_allocated_tensors": len(self.rco_bit_map),
        }

    def _iter_lora_wrappers(self):
        for lidx, mpath in self.lora_paths:
            cur = self.suffix_layers[lidx]
            for p in mpath.split("."):
                cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
            yield lidx, mpath, cur

    def _set_adapters_enabled(self, enabled: bool) -> None:
        for _, _, mod in self._iter_lora_wrappers():
            mod.adapter_enabled = enabled

    def _forward_container(self, h_mx: Any) -> Any:
        from mlx_lm.models.base import create_attention_mask

        mask = create_attention_mask(h_mx)
        h = h_mx
        for blk in self.container.blocks:
            h = blk(h, mask, cache=None)
        return self.container.norm(h)

    def cache_reference_logprobs(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
    ) -> int:
        mx = self.mx
        computed = 0
        self._set_adapters_enabled(False)
        try:
            for ex in examples:
                if cache.get_ref_logprob(ex.cache_key) is not None:
                    continue
                h_mx = mx.array(cache.get(ex.cache_key)[None, :, :], dtype=mx.bfloat16)
                h_out = self._forward_container(h_mx)
                nll_sum, _ = mlx_chunked_supervised_nll_sum(
                    h_out, ex.labels, self.container.head, chunk_tokens=chunk_tokens
                )
                mx.eval(nll_sum)
                cache.set_ref_logprob(ex.cache_key, -float(nll_sum.item()))
                computed += 1
            if computed > 0:
                cache.flush_index()
        finally:
            self._set_adapters_enabled(True)
        return computed

    def train_step(
        self,
        batch: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        step: int,
        total_steps: int,
        config: RunConfig,
        sampled_depth: int | None = None,
    ) -> dict[str, Any]:
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map

        mx = self.mx
        self._set_adapters_enabled(True)
        warmup = max(1, int(round(total_steps * config.warmup_ratio)))
        if step <= int(config.freeze_lora_steps):
            lr = 0.0
        elif step <= warmup:
            lr = config.learning_rate * (float(step) / float(warmup))
        else:
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            lr = max(0.0, config.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))))
        self.optimizer.learning_rate = lr

        acc_grads = None
        total_loss = 0.0
        total_tokens = 0

        if config.objective == "dpo":
            pairs: dict[str, dict[str, TokenizedExample]] = {}
            for ex in batch:
                pairs.setdefault(ex.pair_id or ex.example_id, {})["chosen" if ex.is_chosen else "rejected"] = ex
            valid = [p for p in pairs.values() if "chosen" in p and "rejected" in p]
            denom = max(1, len(valid))

            def _dpo_fn(model: Any, hc_mx: Any, yc: list[int], hr_mx: Any, yr: list[int], rc: float, rr: float):
                nll_c, _ = mlx_chunked_supervised_nll_sum(
                    self._forward_container(hc_mx), yc, model.head, chunk_tokens=config.ce_chunk_tokens
                )
                nll_r, _ = mlx_chunked_supervised_nll_sum(
                    self._forward_container(hr_mx), yr, model.head, chunk_tokens=config.ce_chunk_tokens
                )
                logits = float(config.dpo_beta) * (((-nll_c) - (-nll_r)) - (rc - rr))
                return nn.losses.log_cosh(logits) * 0.0 + mx.logaddexp(mx.array(0.0), -logits)

            vg = nn.value_and_grad(self.container, _dpo_fn)
            for pair in valid:
                ec, er = pair["chosen"], pair["rejected"]
                hc = mx.array(cache.get(ec.cache_key)[None, :, :], dtype=mx.bfloat16)
                hr = mx.array(cache.get(er.cache_key)[None, :, :], dtype=mx.bfloat16)
                rc = cache.get_ref_logprob(ec.cache_key) or 0.0
                rr = cache.get_ref_logprob(er.cache_key) or 0.0
                loss_mx, grads = vg(self.container, hc, ec.labels, hr, er.labels, rc, rr)
                mx.eval(loss_mx, grads)
                total_loss += float(loss_mx.item()) / float(denom)
                total_tokens += ec.supervised_tokens + er.supervised_tokens
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
        else:
            denom = max(1, len(batch))

            def _ce_fn(model: Any, h_in: Any, labels: list[int]):
                h_out = self._forward_container(h_in)
                loss, _ = mlx_chunked_ce_loss(
                    h_out, labels, model.head, chunk_tokens=config.ce_chunk_tokens
                )
                return loss

            vg = nn.value_and_grad(self.container, _ce_fn)
            for ex in batch:
                h_mx = mx.array(cache.get(ex.cache_key)[None, :, :], dtype=mx.bfloat16)
                loss_mx, grads = vg(self.container, h_mx, ex.labels)
                mx.eval(loss_mx, grads)
                total_loss += float(loss_mx.item()) / float(denom)
                total_tokens += ex.supervised_tokens
                acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)

        if acc_grads is not None:
            mean_grads = tree_map(lambda g: g / float(denom), acc_grads)
            clipped_grads, gnorm = optim.clip_grad_norm(mean_grads, max_norm=config.max_grad_norm)
            self.optimizer.update(self.container, clipped_grads)
            mx.eval(self.container.parameters(), self.optimizer.state, gnorm)
            grad_norm_val = float(gnorm.item())
        else:
            grad_norm_val = 0.0

        return {
            "loss": round(total_loss, 6),
            "grad_norm": round(grad_norm_val, 6),
            "lr": lr,
            "supervised_tokens": total_tokens,
            "active_memory_gb": self.active_memory_gb(),
        }

    def evaluate_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
        adapter_enabled: bool = True,
        loop_depth: int | None = None,
    ) -> dict[str, Any]:
        mx = self.mx
        self._set_adapters_enabled(adapter_enabled)
        total_nll = 0.0
        total_sup = 0
        try:
            for ex in examples:
                h_mx = mx.array(cache.get(ex.cache_key)[None, :, :], dtype=mx.bfloat16)
                h_out = self._forward_container(h_mx)
                nll_sum, n_sup = mlx_chunked_supervised_nll_sum(
                    h_out, ex.labels, self.container.head, chunk_tokens=chunk_tokens
                )
                mx.eval(nll_sum)
                total_nll += float(nll_sum.item())
                total_sup += n_sup
        finally:
            self._set_adapters_enabled(True)

        mean_nll = total_nll / max(1, total_sup)
        return {
            "nll": round(mean_nll, 6),
            "perplexity": round(math.exp(min(20.0, mean_nll)), 4),
            "supervised_tokens": total_sup,
            "adapter_enabled": adapter_enabled,
            "loop_depth": loop_depth or 1,
        }

    def generate_text(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        adapter_enabled: bool = True,
    ) -> list[int]:
        from mlx_lm.models.base import create_attention_mask

        mx = self.mx
        self._set_adapters_enabled(adapter_enabled)
        ids = list(prompt_ids)

        skel = self._make_skeleton()
        emb_mod = skel.model.embed_tokens
        skel.model.layers = []
        emb_np = self.streamer.load_tensors_f32(self.streamer.keys_for_non_layer("embed"))
        san = self._sanitize_weights(skel, emb_np)
        emb_mod.load_weights(
            [(k.removeprefix("model.embed_tokens."), v) for k, v in san.items() if "embed_tokens" in k],
            strict=False,
        )
        mx.eval(emb_mod.parameters())
        del skel, emb_np, san

        try:
            for _ in range(max_new_tokens):
                h = emb_mod(mx.array([ids], dtype=mx.int32))
                mask = create_attention_mask(h)
                for lidx in range(self.boundary_layer):
                    layer = self._load_single_layer(lidx)
                    h = layer(h, mask, cache=None)
                    mx.eval(h)
                    del layer
                h_final = self._forward_container(h)
                logits = self.container.head(h_final[:, -1, :]).astype(mx.float32)
                if temperature > 1e-5:
                    nxt = int(mx.random.categorical(logits / float(temperature)).item())
                else:
                    nxt = int(mx.argmax(logits, axis=-1).item())
                ids.append(nxt)
                eos_cfg = self.streamer.config.get("eos_token_id")
                eos_set = set(eos_cfg) if isinstance(eos_cfg, list) else ({int(eos_cfg)} if eos_cfg is not None else set())
                if nxt in eos_set:
                    break
        finally:
            del emb_mod
            gc.collect()
            mx.clear_cache()
            self._set_adapters_enabled(True)
        return ids[len(prompt_ids) :]

    def save_checkpoint(self, ckpt_dir: Path, metadata: dict[str, Any]) -> None:
        mx = self.mx
        parent = ckpt_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=str(parent), prefix=f".{ckpt_dir.name}.tmp."))
        try:
            tensors: dict[str, Any] = {}
            for lidx, mpath, mod in self._iter_lora_wrappers():
                tensors[f"model.layers.{lidx}.{mpath}.lora_a"] = mod.lora_a
                tensors[f"model.layers.{lidx}.{mpath}.lora_b"] = mod.lora_b
            if tensors:
                mx.save_safetensors(str(tmp_dir / "adapters.safetensors"), tensors)
            (tmp_dir / "state.json").write_text(json.dumps(metadata, indent=2))
            if ckpt_dir.exists():
                import shutil

                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
        except Exception:
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def load_checkpoint(self, ckpt_dir: Path) -> dict[str, Any]:
        mx = self.mx
        # Never .resolve() before mx.load(): HF Hub symlinks point to extensionless blobs which break mx.load format detection (REVIEW §4.1)
        st_path = Path(os.path.abspath(str(ckpt_dir / "adapters.safetensors")))
        if st_path.is_file():
            loaded = mx.load(str(st_path))
            for lidx, mpath, mod in self._iter_lora_wrappers():
                mod.lora_a = loaded[f"model.layers.{lidx}.{mpath}.lora_a"]
                mod.lora_b = loaded[f"model.layers.{lidx}.{mpath}.lora_b"]
            mx.eval(self.container.parameters())
        return json.loads((ckpt_dir / "state.json").read_text())

    def export_adapters(self, export_dir: Path, config: RunConfig) -> dict[str, Any]:
        mx = self.mx
        export_dir.mkdir(parents=True, exist_ok=True)
        mlx_dir = export_dir / "mlx_adapter"
        peft_dir = export_dir / "peft"
        sushi_dir = export_dir / "sushi_adapter"
        for d in (mlx_dir, peft_dir, sushi_dir):
            d.mkdir(parents=True, exist_ok=True)

        mlx_t: dict[str, Any] = {}
        peft_t: dict[str, Any] = {}
        sushi_t: dict[str, Any] = {}
        layer_set: set[int] = set()

        for lidx, mpath, mod in self._iter_lora_wrappers():
            layer_set.add(lidx)
            key = f"model.layers.{lidx}.{mpath}"
            mlx_t[f"{key}.lora_a"] = mod.lora_a
            mlx_t[f"{key}.lora_b"] = mod.lora_b
            peft_t[f"base_model.model.{key}.lora_A.weight"] = mx.transpose(mod.lora_a)
            peft_t[f"base_model.model.{key}.lora_B.weight"] = mx.transpose(mod.lora_b)
            sushi_t[f"blocks.{lidx}.{mpath}.lora_a"] = mod.lora_a
            sushi_t[f"blocks.{lidx}.{mpath}.lora_b"] = mod.lora_b

        mx.save_safetensors(str(mlx_dir / "adapters.safetensors"), mlx_t)
        mx.save_safetensors(str(peft_dir / "adapter_model.safetensors"), peft_t)
        mx.save_safetensors(str(sushi_dir / "adapter.safetensors"), sushi_t)

        (mlx_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "fine_tune_type": "lora",
                    "num_layers": len(layer_set),
                    "lora_parameters": {
                        "rank": config.lora_rank,
                        "alpha": config.lora_alpha,
                        "scale": config.lora_alpha / float(config.lora_rank),
                        "dropout": config.lora_dropout,
                        "keys": list(config.target_modules),
                    },
                },
                indent=2,
            )
        )
        (peft_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "base_model_name_or_path": config.model,
                    "r": config.lora_rank,
                    "lora_alpha": config.lora_alpha,
                    "lora_dropout": config.lora_dropout,
                    "target_modules": list(config.target_modules),
                    "bias": "none",
                    "layers_to_transform": sorted(layer_set),
                },
                indent=2,
            )
        )
        (sushi_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "format": "layerstream-sushi-wide1",
                    "base_model": config.model,
                    "boundary_layer": self.boundary_layer,
                    "rank": config.lora_rank,
                    "scale": config.lora_alpha / float(config.lora_rank),
                },
                indent=2,
            )
        )
        return {
            "peft_dir": str(peft_dir),
            "mlx_adapter_dir": str(mlx_dir),
            "sushi_adapter_dir": str(sushi_dir),
            "num_lora_tensors": len(peft_t),
        }

    def active_memory_gb(self) -> float:
        try:
            return round(self.mx.get_active_memory() / (1024**3), 3)
        except Exception:
            import psutil

            return round(psutil.Process().memory_info().rss / (1024**3), 3)
