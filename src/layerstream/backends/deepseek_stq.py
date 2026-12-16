"""Last-block DeepSeek V4.1 SFT with the optional exl3_mlx engine.

The state crossing layer 39 includes layer 36's selected indices. The
engine's normal layer-36 loader discards them because 36 recomputes them.
"""

import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np

from ..deepseek_data import Encoder, prepare_dataset, provenance


def _token_map(root, config):
    from tokenizers import Regex, Tokenizer, normalizers

    from ..data import prepare_hf_tokenizer

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    runner = prepare_hf_tokenizer(tok)
    id_lookup = runner if hasattr(runner, "id_to_token") else tok
    # Match DeepSeek's compressed vocabulary, including whitespace-only tokens.
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex("^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    unique = {}
    ids = np.empty(config["vocab_size"], dtype=np.uint32)
    for i in range(len(ids)):
        text = runner.decode([i], skip_special_tokens=False)
        key = id_lookup.id_to_token(i) if "\ufffd" in text else normalizer.normalize_str(text) or text
        ids[i] = unique.setdefault(key, len(unique))
    if len(unique) != config["engram_compressed_vocab_size"]:
        raise ValueError("DeepSeek compressed vocabulary mismatch")
    return ids


def _view(root, dest, *, last_only=False):
    """Resolve zero-padded public shard names in a private read-only model view."""
    for name in ("model-globals.safetensors", "config.json"):
        (dest / name).symlink_to((root / name).resolve(strict=True))
    for i in range(39 if last_only else 0, 40):
        for kind in ("trunk", "layer"):
            name = f"model-{kind}-{i}.safetensors"
            source = root / name
            if not source.is_file():
                source = root / f"model-{kind}-{i:02d}.safetensors"
            (dest / name).symlink_to(source.resolve(strict=True))


def _state(mx, path, length):
    tensors = mx.load(str(path / "state.safetensors"))
    h, pre = tensors["h"][0], tensors["pre"][0]
    keys = ("shared_kv", "index_keys", "selected", "candidates")
    state = {name: [tensors[f"kv{i}"][0]] for i, name in enumerate(keys)}
    if (
        h.shape[0] != length
        or pre.shape[0] != length
        or any(x.shape[0] != length or not x.size for (x,) in state.values())
    ):
        raise ValueError("Incomplete DeepSeek layer-39 state")
    return h, pre, state


def _gradient_groups(rows, offsets, step, accumulation, size):
    """Preserve the global optimizer schedule, including unequal rank shares."""
    first = (step - 1) * accumulation
    for start in range(0, len(offsets), size):
        yield [rows[(first + offset) % len(rows)] for offset in offsets[start : start + size]]


def train(trainer, *, resume):
    size = trainer.config.deepseek_expert_cache_gb
    if size is None:
        return _train(trainer, resume=resume)
    from exl3_mlx import block

    previous = dict(block.FAST)
    try:
        block.set_fast(prefetch=4, lazy_decode=True)
        return _train(trainer, resume=resume)
    finally:
        block.set_fast(**previous)


def _train(trainer, *, resume):
    import mlx.core as mx

    try:
        from exl3_mlx import stqtrain as engine
        from exl3_mlx.precision import require_tier_a
        from exl3_mlx.prefix import engram_rows, producer, writer
    except ImportError as exc:
        raise ImportError("Set PYTHONPATH to the mlx-stq-trainer/src checkout") from exc

    cfg = trainer.config
    if (
        resume
        or cfg.objective != "sft"
        or cfg.boundary_layer not in (None, 39)
        or cfg.backend == "torch"
        or cfg.lora_rank < 1
        or cfg.train_full_suffix
        or cfg.cache.purge_prefix_shards
        or cfg.warmstart_from
        or cfg.batch_size != 1
        or cfg.quant_mode not in ("auto", "stq_175", "stq_270")
        or cfg.lora_dropout
    ):
        raise ValueError(
            "DeepSeek STQ supports fresh MLX layer-39 LoRA SFT, batch 1, no dropout or purge"
        )
    root = Path(cfg.model).expanduser().resolve()
    raw = json.loads((root / "config.json").read_text())
    c = raw.get("text_config", raw)
    if c["num_hidden_layers"] != 40 or c["engram_layer_ids"] != [1, 14]:
        raise ValueError("Expected DeepSeek V4.1 Flash 1017")
    cfg.boundary_layer, cfg.quant_mode, cfg.backend = 39, trainer.spec.native_quant or "stq_175", "mlx"
    cfg.cache.cache_dtype = "bf16"
    out = trainer.out_dir
    if (out / "states").exists():
        raise FileExistsError("Choose a new output directory for DeepSeek SFT")
    budget = cfg.target_memory_gb or 24
    reserve = 4 if cfg.reserve_memory_gb is None else cfg.reserve_memory_gb
    limit = int((budget - reserve) * 2**30)
    if limit <= 0:
        raise ValueError("No available MLX memory")
    if (cfg.deepseek_expert_cache_gb or 0) * 10**9 >= limit:
        raise ValueError("The expert cache must leave room for MLX model allocations")
    mx.set_memory_limit(limit)
    mx.set_cache_limit(64 << 20)
    mx.reset_peak_memory()
    require_tier_a()

    def memory():
        return dict(
            active_memory_gb=mx.get_active_memory() / 2**30,
            peak_memory_gb=mx.get_peak_memory() / 2**30,
            memory_limit_gb=limit / 2**30,
        )

    trainer.sampler.device_sample = memory

    def check(stage):
        if mx.get_peak_memory() > limit:
            raise MemoryError(f"DeepSeek {stage} exceeded {limit / 2**30:.2f} GiB")

    cfg.save(out / "run_config.json")
    tokenizer = Encoder(root)
    ds = prepare_dataset(
        cfg.data, tokenizer, val_data_path=cfg.val_data, max_seq_len=cfg.max_seq_len, seed=cfg.seed
    )
    report = ds.summary()
    (out / "dataset_summary.json").write_text(json.dumps(report, indent=2))
    trainer._update_status(state="running", phase="precaching_frozen_layers")
    from .. import deepseek_eval, deepseek_tail
    from ..trainer import _atomic_write_json

    identity = deepseek_eval.identity(root)
    pack = dict(
        suffix=deepseek_eval.suffix_identity(root),
        base_identity=identity,
        engine_semantics=engine.ENGINE_SEMANTICS,
    )
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        view = Path(tmp)
        _view(root, view, last_only=cfg.require_cache)
        if cfg.require_cache:
            from ..deepseek_handoff import stage_states

            def progress(i, total):
                trainer._update_status(
                    precache_progress=dict(stage="import", completed_stages=i, total_stages=total)
                )

            pack["prefix"] = stage_states(
                cfg.cache.cache_dir, out, ds, c, pack, cfg.cache.disk_quota_gb, progress
            )
            rows = [
                deepseek_eval.row(ex, out / "states" / ex.cache_key) for ex in ds.train + ds.val
            ]
        else:
            tables, token_map, layout = deepseek_eval.tables(root, c, engram_rows)
            pack["prefix"] = deepseek_eval.prefix_identity(root)
            prefix = producer.MlxPrefixProducer(
                view,
                c,
                globals_path=str(view / "model-globals.safetensors"),
                engram_source=tables,
                token_map=token_map,
                layout=layout,
                boundary=39,
            )
            rows = []
            cache_bytes = 0
            examples = ds.train + ds.val
            unique = list({ex.cache_key: ex for ex in examples}.values())
            total = math.ceil(len(unique) / cfg.deepseek_group_size) * cfg.boundary_layer

            def layer_done(i, *_):
                check(f"layer {i}")
                trainer._update_status(
                    precache_progress=dict(
                        stage="layers",
                        layer=i,
                        completed_stages=prior + i + 1,
                        total_stages=total,
                        group_size=len(group),
                        **memory(),
                    )
                )

            for start in range(0, len(unique), cfg.deepseek_group_size):
                prior = start // cfg.deepseek_group_size * cfg.boundary_layer
                group = unique[start : start + cfg.deepseek_group_size]
                hs, pres, states = prefix.run(
                    [ex.input_ids[:-1] for ex in group],
                    log=lambda _: None,
                    on_layer=layer_done,
                )
                for ex, h, pre, state in zip(group, hs, pres, states, strict=True):
                    entry = out / "states" / ex.cache_key
                    arrays = prefix.entry_state(h, pre, state)
                    cache_bytes += sum(a.nbytes for a in arrays.values())
                    if cache_bytes > cfg.cache.disk_quota_gb * 2**30:
                        raise OSError("DeepSeek state cache exceeds disk quota")
                    entry.mkdir(parents=True)
                    writer.save_safetensors(entry / "state.safetensors", arrays)
                    del arrays
                del hs, pres, states, h, pre, state
                progress = dict(
                    stage="rows",
                    completed_stages=prior + cfg.boundary_layer,
                    total_stages=total,
                    completed_rows=start + len(group),
                    total_rows=len(unique),
                    group_size=len(group),
                    **memory(),
                )
                trainer._emit_event("precache_progress", progress)
                trainer._update_status(precache_progress=progress)
            rows = [deepseek_eval.row(ex, out / "states" / ex.cache_key) for ex in examples]
            del prefix
        record = {**deepseek_eval.receipt(out, ds), **provenance(ds), **pack}
        _atomic_write_json(out / "deepseek_states.json", record)
        if cfg.cache_only:
            trainer._update_status(state="completed", phase="cache_ready", step=0)
            return {"state": "completed", "step": 0, "exports": {"deepseek_cache": str(out)}}
        mx.clear_cache()
        if cfg.deepseek_expert_cache_gb:
            from exl3_mlx import block

            block.set_fast(
                prefetch=4, lazy_decode=True, expert_cache_gb=cfg.deepseek_expert_cache_gb
            )

        class LastBlock(engine.Model):
            def load_row(self, entry, n, comp=None):
                return _state(mx, entry, n)

        model = LastBlock(view, layers=(39,), boundary=39)
        sites = ("wq_a", "wo_b")
        lora = engine.init_lora(model.weights, model.layers, sites, cfg.lora_rank, cfg.seed)
        params = engine.lora_to_tensors(lora)
        ring = getattr(trainer, "deepseek_ring", None)
        if ring:
            ring.verify(cfg, record, params)
            trainer._update_status(distributed=dict(rank=ring.rank, rows=ring.counts))
        offsets = ring.offsets if ring else range(cfg.grad_accum_steps)
        optimizer = engine.new_opt(params)
        scale = cfg.lora_alpha / cfg.lora_rank
        validation = rows[len(ds.train) :]

        def evaluate(adapters):
            if cfg.deepseek_skip_prompt_experts:
                parts = []
                size = cfg.deepseek_group_size
                for i in range(0, len(validation), size):
                    parts.extend(
                        deepseek_tail.logprobs(model, validation[i : i + size], adapters, scale)
                    )
                    check("evaluation")
            else:
                parts = [model.logprob(row, adapters, scale) for row in validation]
            values = np.concatenate(parts)
            check("evaluation")
            if not np.isfinite(values).all():
                raise FloatingPointError("Non-finite DeepSeek validation loss")
            return float(-values.mean())

        base = evaluate(lora)
        trainer._emit_event("validation", dict(step=0, nll=base))
        trainer._update_status(phase="training", total_steps=cfg.steps)
        for step in range(1, cfg.steps + 1):
            started = time.monotonic()
            accum = {k: np.zeros_like(v) for k, v in params.items()}
            for group in _gradient_groups(
                rows[: len(ds.train)], offsets, step, cfg.grad_accum_steps, cfg.deepseek_group_size
            ):
                scales = [
                    engine.sft_token_scale(len(r["input_ids"]) - r["loss_start"]) for r in group
                ]
                if cfg.deepseek_skip_prompt_experts:
                    results = deepseek_tail.gradients(model, group, lora, scale, scales)
                elif len(group) > 1:
                    results = model.rows_grads(group, lora, scale, scales)
                else:
                    results = [model.row_grads(group[0], lora, scale, scales[0])]
                check("backward")
                if len(results) != len(group):
                    raise ValueError("DeepSeek returned an incomplete gradient group")
                for grads, info in results:
                    if info["route_flips_recompute"]:
                        raise ValueError("Routing changed during DeepSeek recomputation")
                    for key, value in engine.grads_to_np(grads).items():
                        accum[key] += value
                del results, grads, info
            stop = trainer.stop_flag_path.exists()
            if ring:
                stop = ring.reduce(accum, stop)
            params, optimizer, stats = engine.clip_and_adam(
                params,
                accum,
                cfg.grad_accum_steps,
                optimizer,
                lr=cfg.learning_rate,
                clip=cfg.max_grad_norm,
            )
            lora = engine.tensors_to_lora(params, model.layers, sites)
            trainer._emit_event(
                "train_step",
                dict(
                    stats,
                    step=step,
                    total_steps=cfg.steps,
                    step_sec=time.monotonic() - started,
                    **memory(),
                ),
            )
            trainer._update_status(step=step)
            if stop:
                break
        trainer._update_status(phase="exporting_and_evaluating")
        loss = evaluate(lora)
        trainer._emit_event("validation", dict(step=step, nll=loss))
        target = out / "exported_adapters" / "deepseek"
        engine.export_adapter(
            lora,
            target,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            base_identity=identity,
            training={"step": step},
        )
        restored = engine.tensors_to_lora(
            engine.load_tensors(target / "adapter.safetensors"), model.layers, sites
        )
        if not math.isclose(evaluate(restored), loss, abs_tol=1e-4):
            raise ValueError("DeepSeek adapter reload loss changed")
    result = {
        "state": "completed" if step == cfg.steps else "stopped",
        "step": step,
        "exports": {"deepseek": str(target)},
        "eval_report": {
            "builtin": {
                "base": {"nll": base},
                "adapter": {"nll": loss},
                "reloaded": True,
                "num_evaluated": len(validation),
                "peak_gib": mx.get_peak_memory() / 2**30,
            }
        },
    }
    _atomic_write_json(out / "export_manifest.json", result["exports"])
    (out / "eval_report.json").write_text(json.dumps(result["eval_report"], indent=2))
    trainer._update_status(**result)
    return result
