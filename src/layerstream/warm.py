"""One resident process per opted-in Mac. Keep only the frozen suffix and tokenizer."""

from __future__ import annotations

import contextlib
import os
import traceback
from pathlib import Path

from .config import RunConfig
from .trainer import LayerStreamTrainer


def supported_model(spec):
    return (
        spec.model_type.startswith("qwen4") and spec.native_quant in ("stq_4", "mlx_affine4")
    ) or (
        spec.model_type.startswith("inkling2_loop") and spec.native_quant == "nvfp4"
    )


def compatible(cfg, resume=False):
    return (
        not resume
        and cfg.backend == "mlx"
        and (cfg.quant_mode in ("stq_4", "mlx_affine4") or (cfg.quant_mode == "nvfp4" and cfg.boundary_layer == 18))
        and cfg.boundary_layer is not None
        and cfg.require_cache
        and not cfg.cache_only
        and cfg.objective == "sft"
        and not cfg.warmstart_from
        and not cfg.train_full_suffix
        and not cfg.lora_dropout
        and cfg.eval.engine == "builtin"
        and (not cfg.eval.compare_generations or cfg.eval.generate_bank)
        and not cfg.native_workspace
        and not cfg.phone_gradient
        and cfg.tracker == "jsonl"
        and Path(cfg.model).expanduser().is_dir()
    )


def signature(cfg):
    root = Path(cfg.model).expanduser().resolve()
    files = []
    for path in sorted(
        [
            *root.glob("*.json"),
            *root.glob("*.safetensors"),
            root / "tokenizer-compat" / "tokenizer.json",
        ]
    ):
        if path.is_file():
            stat = path.stat()
            files.append((path.name, stat.st_size, stat.st_mtime_ns, stat.st_ino))
    return (
        str(root),
        files,
        cfg.boundary_layer,
        cfg.quant_mode,
        cfg.lora_rank,
        cfg.lora_alpha,
        tuple(cfg.target_modules),
        tuple(cfg.lora_layers or ()),
        cfg.freeze_readout_layers,
        cfg.pin_suffix_layers,
        cfg.seed,
        cfg.target_memory_gb,
        cfg.reserve_memory_gb,
        cfg.stq_resident_gb,
        cfg.cache.evict_os_page_cache,
    )


class Session:
    def __init__(self):
        self.backend = None
        self.tokenizer = None
        self.initial = None
        self.info = None

    def setup(self, backend, k, cfg):
        from .optimizations import StepRNGStreams

        if getattr(backend, "name", "") == "torch":
            import torch

            torch.manual_seed(cfg.seed)
            if self.initial is None:
                self.info = backend.setup_suffix(k, cfg)
                self.initial = backend.snapshot_trainable_weights()
                return dict(self.info, resident_reuse=False)

            backend.restore_trainable_weights(self.initial)
            backend._rng_streams = StepRNGStreams(cfg.seed)
            backend._set_adapters_enabled(True)
            param_groups = []
            if getattr(backend, "_lora_params", None):
                param_groups.append(
                    {
                        "name": "lora",
                        "params": backend._lora_params,
                        "lr": cfg.learning_rate,
                        "weight_decay": cfg.weight_decay,
                    }
                )
            if getattr(backend, "workspace_entry", None) is not None:
                mixer_p = backend.workspace_entry.mixer_parameters()
                gate_p = backend.workspace_entry.gate_parameters()
                if mixer_p:
                    param_groups.append(
                        {
                            "name": "entry_mixer",
                            "params": mixer_p,
                            "lr": cfg.learning_rate,
                            "weight_decay": cfg.weight_decay,
                        }
                    )
                if gate_p:
                    param_groups.append(
                        {
                            "name": "entry_gates",
                            "params": gate_p,
                            "lr": cfg.learning_rate * cfg.gate_lr_mult,
                            "weight_decay": 0.0,
                        }
                    )
            backend.optimizer = torch.optim.AdamW(param_groups)
            if hasattr(backend, "reset_geometry_state"):
                backend.reset_geometry_state(cfg)
            return dict(
                self.info,
                resident_reuse=True,
                active_memory_gb=backend.active_memory_gb(),
            )

        import mlx.optimizers as optim
        from mlx.utils import tree_map

        mx = backend.mx
        mx.random.seed(cfg.seed)
        if self.initial is None:
            self.info = backend.setup_suffix(k, cfg)
            self.initial = tree_map(lambda v: mx.array(v), backend.container.trainable_parameters())
            mx.eval(self.initial)
            return dict(self.info, resident_reuse=False)

        backend.container.update(tree_map(lambda v: mx.array(v), self.initial))
        backend._rng_streams = StepRNGStreams(cfg.seed)
        backend._set_adapters_enabled(True)
        backend.lora_optimizer = optim.AdamW(
            learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        backend.gate_optimizer = optim.AdamW(
            learning_rate=cfg.learning_rate * cfg.gate_lr_mult, weight_decay=0
        )
        backend.mixer_optimizer = optim.AdamW(learning_rate=cfg.learning_rate, weight_decay=0)
        if hasattr(backend, "reset_geometry_state"):
            backend.reset_geometry_state(cfg)
        mx.eval(backend.container.parameters())
        mx.clear_cache()
        mx.reset_peak_memory()
        return dict(
            self.info,
            resident_reuse=True,
            active_memory_gb=backend.active_memory_gb(),
            peak_memory_gb=backend.peak_memory_gb(),
            process_rss_gb=backend.process_rss_gb(),
        )


_session = None
_key = None


def run_job(workspace, config_file, replica):
    global _session, _key
    os.chdir(workspace)
    cfg = RunConfig.load(config_file)
    if not compatible(cfg):
        raise ValueError("Ineligible warm job")
    key = signature(cfg)
    if _session is None:
        _session, _key = Session(), key
    elif _key != key:
        raise ValueError("Model or configuration changed during worker dispatch")
    with (
        (Path(cfg.output_dir) / "worker.log").open("a") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        try:
            trainer = LayerStreamTrainer(cfg)
            if not supported_model(trainer.spec) or trainer.spec.native_quant != cfg.quant_mode:
                raise ValueError("Resident workers require Qwen4 STQ 4bpw or Inkling 2 Mini NVFP4")
            trainer.resident = _session
            trainer.replica = replica
            trainer.run()
        except Exception:
            traceback.print_exc()
            raise
