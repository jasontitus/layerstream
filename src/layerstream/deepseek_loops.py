"""Full DeepSeek Flash 1017 recurrence with a boundary-20 cache and Sushi export."""

import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .backends.deepseek_stq import _view
from .deepseek_data import Encoder, prepare_dataset
from .deepseek_eval import identity, prefix_identity, row, sha, tables


def prefix_groups(examples, token_limit=4096):
    group, size = [], 0
    for ex in examples:
        if group and (len(group) >= 4 or size + ex.seq_len > token_limit):
            yield group
            group, size = [], 0
        group.append(ex)
        size += ex.seq_len
    if group:
        yield group


def _find_think_spans(ids, start, think_start, think_end, loss_mask=None):
    """Extract all (span_start, think_end_idx) pairs inside ids[start:] (supporting multi-turn X-Ray repair traces)."""
    spans = []
    pos = start
    n_ids = len(ids)
    while pos < n_ids:
        # Either the assistant turn started right after a prompt/turn-header `<think>` at `pos - 1`,
        # or `<think>` appears inside `ids[pos:]`.
        if pos > 0 and ids[pos - 1] == think_start and (loss_mask is None or loss_mask[pos]):
            s0 = pos
        else:
            try:
                ts_idx = ids.index(think_start, pos)
            except ValueError:
                break
            s0 = ts_idx + 1
        try:
            te_idx = ids.index(think_end, s0)
        except ValueError:
            raise ValueError("Unclosed <think> span in supervised assistant turn")
        if loss_mask is None or (loss_mask[s0] and loss_mask[te_idx]):
            if te_idx > s0:
                spans.append((s0, te_idx))
        pos = te_idx + 1
    return spans


def supervision(ex, path, tokenizer, balance=False):
    """Keep native single-turn OR multi-turn X-Ray repair reasoning spans (with exact loss_mask & think_spans)."""
    ids = ex.input_ids
    explicit_mask = getattr(ex, "loss_mask", None)
    explicit_spans = getattr(ex, "think_spans", None)
    labels = getattr(ex, "labels", None)

    has_multiturn_labels = False
    if explicit_mask is None and labels is not None:
        first_sup = next((i for i, x in enumerate(labels) if i and x != -100), None)
        if first_sup is not None and any(x == -100 for x in labels[first_sup:]):
            has_multiturn_labels = True
            explicit_mask = [int(i > 0 and x != -100) for i, x in enumerate(labels)]

    if explicit_mask is not None:
        mask = [int(x) for x in explicit_mask]
        start = next((i for i, m in enumerate(mask) if i and m), None)
        if start is None or len(mask) != len(ids):
            raise ValueError("Invalid multi-turn DeepSeek loss_mask")
        r = dict(entry=path, input_ids=ids, loss_start=start, id=ex.example_id, kind="sup", mode="direct", loss_mask=mask)
        spans = (
            [(int(a), int(b)) for a, b in explicit_spans]
            if explicit_spans is not None
            else _find_think_spans(ids, start, tokenizer.think_start, tokenizer.think_end, loss_mask=mask)
        )
        if spans:
            r.update(
                mode="think",
                think_tokens=sum(b - a for a, b in spans),
                think_end=spans[-1][1],
                think_spans=spans,
            )
        return r

    r = dict(row(ex, path), id=ex.example_id, kind="sup", mode="direct")
    start = r["loss_start"]

    n_ends = ids[start:].count(tokenizer.think_end)
    if n_ends == 0:
        if ids[start - 1] == tokenizer.think_start:
            raise ValueError("Expected one supervised reasoning boundary")
        return r
    if n_ends > 1:
        spans = _find_think_spans(ids, start, tokenizer.think_start, tokenizer.think_end)
        if not spans or ids[-1] != tokenizer.eos:
            raise ValueError("Incomplete multi-turn DeepSeek reasoning example")
        mask = [0] * start + [1] * (len(ids) - start)
        r.update(
            mode="think",
            think_tokens=sum(b - a for a, b in spans),
            think_end=spans[-1][1],
            loss_mask=mask,
            think_spans=spans,
        )
        return r

    if ids[start - 1] != tokenizer.think_start:
        return r
    end = ids.index(tokenizer.think_end, start)
    n, answer = end - start, len(ids) - end - 1
    if n < 1 or answer < 2 or ids[-1] != tokenizer.eos:
        raise ValueError("Incomplete DeepSeek reasoning example")
    r.update(mode="think", think_tokens=n, think_end=end)
    if balance:
        # Keep the full context. Sample evenly across the reasoning targets so
        # the complete answer gets at least half the loss excluding the separator.
        mask = [0] * end + [1] * (answer + 1)
        k = min(n, answer)
        for i in range(k):
            mask[start + ((2 * i + 1) * n) // (2 * k)] = 1
        r.update(loss_mask=mask, think_spans=[(start, end)])
    return r


def cache_rows(args, dataset, view, log, tokenizer):
    import mlx.core as mx
    from exl3_mlx import stqtrain
    from exl3_mlx.prefix import engram_rows, producer, writer

    root = args.model
    config = json.loads((root / "config.json").read_text())
    config = config.get("text_config", config)
    fingerprint = [identity(root), prefix_identity(root), stqtrain.ENGINE_SEMANTICS, 20, "b20-v1"]
    folder = (
        args.cache / hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    )
    folder.mkdir(exist_ok=True, parents=True)
    examples = (
        dataset.train
        if getattr(args, "skip_loss_validation", False)
        else dataset.train + dataset.val
    )
    missing = []
    for ex in {item.cache_key: item for item in examples}.values():
        dest = folder / ex.cache_key
        if dest.exists():
            receipt = json.loads((dest / "receipt.json").read_text())
            if receipt != {"key": ex.cache_key, "sha": sha(dest / "state.safetensors")}:
                raise ValueError("DeepSeek boundary cache integrity check failed")
        else:
            missing.append(ex)
    if missing and getattr(args, "gradient_bank", None) == "only":
        raise ValueError("Missing boundary state in cached-only mode")
    if missing:
        source, token_map, layout = tables(root, config, engram_rows)
        runner = producer.MlxPrefixProducer(
            view,
            config,
            globals_path=str(view / "model-globals.safetensors"),
            engram_source=source,
            token_map=token_map,
            layout=layout,
            boundary=20,
        )
        for group in prefix_groups(missing):
            hs, pres, states = runner.run(
                [ex.input_ids[:-1] for ex in group],
                log=lambda _: None,
                on_layer=lambda layer, *_: log(
                    "prefix", layer=layer, peak_gib=mx.get_peak_memory() / 2**30
                ),
            )
            for ex, h, pre, state in zip(group, hs, pres, states, strict=True):
                dest = folder / ex.cache_key
                import tempfile

                staged = Path(tempfile.mkdtemp(prefix="cache-", dir=folder))
                writer.save_safetensors(
                    staged / "state.safetensors", runner.entry_state(h, pre, state)
                )
                (staged / "receipt.json").write_text(
                    json.dumps(dict(key=ex.cache_key, sha=sha(staged / "state.safetensors")))
                )
                staged.rename(dest)
    log("cache", new=len(missing), reused=len(examples) - len(missing))
    return [
        supervision(ex, folder / ex.cache_key, tokenizer, getattr(args, "balance", False))
        for ex in examples
    ]


@contextmanager
def _block_decoder(block, mode):
    """Override only the decoder used by the isolated trainer's layer blocks."""
    if mode == "trainer":
        yield
        return
    if mode not in ("metal", "metal-f32"):
        raise ValueError("LAYERSTREAM_DEEPSEEK_DECODE must be trainer, metal or metal-f32")
    import mlx.core as mx

    from .models.stq.decode import decode

    original = block.stq
    if not mx.metal.is_available() or original.decode_backend() != "metal":
        raise RuntimeError("DeepSeek Metal decode needs an active Metal backend")

    class BlockSTQ:
        # Preserve the trainer's reader, including its pair-major unpacking.
        def __getattr__(self, name):
            return getattr(original, name)

        def decode(self, packed, decoder):
            wide = mode == "metal-f32" and decoder.is_pair
            return decode(packed, decoder, out_dtype=mx.float32 if wide else mx.float16)

    block.stq = BlockSTQ()
    try:
        yield
    finally:
        block.stq = original


def fit(args, log):
    from exl3_mlx import block

    mode = os.environ.get("LAYERSTREAM_DEEPSEEK_DECODE", "trainer")
    with _block_decoder(block, mode):
        log("decoder", mode=mode)
        return _fit(args, log, mode)


def optimizer_settings(args):
    """The entry-only arm keeps the inherited core and coda exactly fixed."""
    if not getattr(args, "entry_only", False):
        return {"lora_lr": args.lr * 0.3}
    # freeze_lora_steps also disables carry dropout and span elision in LoopSFT.
    # A zero rate keeps both LoRA matrices unchanged while allowing those losses.
    return dict(
        lora_lr=0.0,
        gm_lr_mult=6.0,
        warmup_frac=0.1,
        lam_kl=0.1,
        kl_stride=64,
        tie_stream_gates=True,
        anchor_dropout=0.35,
        partial_anchor_dropout=True,
        cot_elision_prob=0.35,
        cot_elision_frac=0.20,
    )


def _fit(args, log, mode):
    import mlx.core as mx
    from exl3_mlx import block, loop, loop_sft
    from exl3_mlx.precision import require_tier_a

    class FixedDepth(loop_sft.LoopSFT):
        def plan(self, step):
            return [(group, args.depth) for group, _ in super().plan(step)]

    mx.set_memory_limit(46 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    require_tier_a()
    root = args.model
    meta = json.loads((args.adapter / "loop.json").read_text())
    control = args.depth == 1
    if (
        meta["core"] != [24, 36]
        or meta["coda"] != [36, 37]
        or (meta["control"] and not control)
        or meta["lora_rank"] != 16
    ):
        raise ValueError("Expected a DeepSeek [24, 36] + coda [36, 37] rank-16 loop/control export")
    has_entry_file = (args.adapter / "entry.safetensors").is_file() and bool(meta.get("entry_sha256"))
    if has_entry_file and sha(args.adapter / "entry.safetensors") != meta["entry_sha256"]:
        raise ValueError("Damaged source entry")
    for role in ("core", "coda"):
        if (
            sha(args.adapter / role / "adapter.safetensors")
            != meta["adapters"][role]["adapter_sha256"]
        ):
            raise ValueError(f"Damaged source {role} adapter")
    encoder = Encoder(root)
    ds = prepare_dataset(
        args.data,
        encoder,
        val_data_path=args.validation,
        max_seq_len=args.max_tokens,
        seed=args.seed,
    )
    if not ds.train or not ds.val or ds.dropped_overlong:
        raise ValueError("Empty split or dropped examples. Check --max-tokens")
    view = args.out / "view"
    if not view.exists():
        view.mkdir()
        _view(root, view)
    elif not getattr(args, "resume_stage", False):
        raise ValueError("Expected a new model view")
    block.set_fast(prefetch=4, lazy_decode=True)
    rows = cache_rows(args, ds, view, log, encoder.encoder)
    log(
        "supervision",
        reasoning_rows=sum(r["mode"] == "think" for r in rows),
        reasoning_tokens=sum(r.get("think_tokens", 0) for r in rows),
        balanced=getattr(args, "balance", False),
    )
    mx.clear_cache()
    block.set_fast(
        prefetch=4,
        lazy_decode=True,
        expert_cache_gb=args.resident_gb,
        expert_f32=mode == "metal-f32",
    )
    spec = loop.LoopSpec(
        24,
        36,
        passes=max(meta["passes"], args.depth),
        lora_mode="stem",
        entry_rank=meta["entry_rank"],
        seed=args.seed + 4242,
        lora_rank=16,
        coda_lora_layers=2,
        delta_rms_match=meta["delta_rms_match"],
    )
    model = loop.LoopModel(view, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    stems = persistent_stems(args.cache / "first-pass")
    model._stem_cache = stems
    model.keep_ffn_side = False
    model.stop_id, model.eos_id = encoder.encoder.think_end, encoder.encoder.eos
    # At T=1 the ordinary loop bypasses both sets of LoRAs. Control mode
    # trains those same sites on visit zero and freezes recurrent entries.
    control = args.depth == 1
    bank = getattr(args, "gradient_bank", None)
    config = loop_sft.SFTConfig(
        steps=args.steps,
        rows_per_step=len(ds.train) if bank else getattr(args, "batch", 1),
        rows_per_pass=1 if bank else getattr(args, "batch", 1),
        ret_frac=0,
        scale=meta["lora_scale"],
        max_train_passes=spec.passes,
        seed=args.seed,
        lr=args.lr,
        gate_lr_mult=args.gate_mult,
        **optimizer_settings(args),
        warmstart_loop=str(args.adapter),
        warmstart_entry="" if (control or meta.get("control")) else str(args.adapter),
        control=control,
        span_shares=getattr(args, "span_shares", None),
        deterministic_ret=bool(getattr(args, "deterministic_ret", False)),
        lora_round=getattr(args, "lora_round", ""),
        prog_margin_w=0.0 if control else 1.0,
        lam_stop=getattr(args, "lam_stop", 0.0),
        guard_eos=getattr(args, "lam_stop", 0.0) > 0,
        stop_ce_mask_below=getattr(args, "stop_ce_mask_below", 0),
    )
    trainer = FixedDepth(model, rows[: len(ds.train)], [], config, args.out)
    if bank:
        from .loop_gradients import install

        install(trainer, args, mode, mx.__version__, Path(loop.__file__).parent, log)
    log("loaded", warmstart=trainer.warmstart_info, peak_gib=mx.get_peak_memory() / 2**30)

    def validate(step):
        import inspect

        start = time.monotonic()
        scorer = loop_sft.val_nll if control else loop_sft.val_nll_multi
        router_diag = {}
        extra_val_kw = {"control_t1": True} if control else {}
        if not control and "router_out" in inspect.signature(scorer).parameters:
            extra_val_kw["router_out"] = router_diag
        scores = scorer(
            model,
            rows[len(ds.train) :],
            [1] if control else sorted({1, 2, 3, args.depth}),
            scale=config.scale,
            batch=config.rows_per_pass,
            **extra_val_kw,
        )
        router_extra = {}
        if router_diag:
            router_extra["router"] = router_diag
            if hasattr(loop, "router_drift_warnings"):
                warns = loop.router_drift_warnings(
                    router_diag,
                    min_jaccard_vs_p0=getattr(config, "router_warn_jaccard", 0.25),
                    min_load_entropy_norm=getattr(config, "router_warn_load_entropy", 0.35),
                    min_weight_entropy_norm=getattr(config, "router_warn_weight_entropy", 0.20),
                )
                if warns:
                    router_extra["router_warnings"] = warns
        log(
            "validation",
            step=step,
            nll_by_T=scores,
            seconds=time.monotonic() - start,
            peak_gib=mx.get_peak_memory() / 2**30,
            **router_extra,
        )

    ckpt = None
    if getattr(args, "resume_stage", False):
        paths = sorted((args.out / "ckpt").glob("step-[0-9]*/state.json"))
        if paths:
            ckpt = paths[-1].parent
            trainer.load(ckpt)
            log("resumed", step=trainer.step)
    validate_loss = not getattr(args, "skip_loss_validation", False)
    if validate_loss and not trainer.step and not getattr(args, "skip_initial", False):
        validate(0)
    interval = getattr(args, "checkpoint_interval", 0)
    for i in range(trainer.step, args.steps):
        if getattr(args, "pause_file", None) and args.pause_file.exists():
            if i and (ckpt is None or ckpt.name != f"step-{i:06d}"):
                trainer.save()
            log("paused", step=i)
            raise SystemExit(75)
        used = [r["id"] for group, _ in trainer.plan(i) for r in group]
        segments = dict(getattr(block, "PROF", {}))
        counters = dict(getattr(block, "STATS", {}))
        metrics = trainer.train_step()
        if getattr(args, "entry_only", False):
            metrics["lora_lr"] = config.lora_lr
        metrics["block_seconds"] = {
            k: v - segments.get(k, 0) for k, v in getattr(block, "PROF", {}).items()
        }
        metrics["block_counters"] = {
            k: v - counters.get(k, 0) for k, v in getattr(block, "STATS", {}).items()
        }
        log("update", step=i + 1, rows=used, metrics=metrics, peak_gib=mx.get_peak_memory() / 2**30)
        if interval and (i + 1) % interval == 0:
            ckpt = trainer.save()
            log("checkpoint", step=i + 1)
    if ckpt is None or ckpt.name != f"step-{args.steps:06d}":
        ckpt = trainer.save()
    exporter = Path(loop.__file__).resolve().parents[2] / "tools" / "loop_export_sushi.py"
    (args.out / "identity.json").write_text(json.dumps(identity(root)))
    if (args.out / "adapter" / "loop.json").is_file():
        if not getattr(args, "resume_stage", False):
            raise ValueError("Unexpected existing export")
    else:
        subprocess.run(
            [
                sys.executable,
                str(exporter),
                str(ckpt),
                "--out",
                str(args.out / "adapter"),
                "--base-identity",
                str(args.out / "identity.json"),
            ],
            check=True,
        )
    if control:
        exported = json.loads((args.out / "adapter" / "loop.json").read_text())
        if not exported["control"] or any(trainer.entry_steps.values()):
            raise ValueError("Control export must bypass recurrent entries")
    log(
        "export",
        entry_steps=trainer.entry_steps,
        sha=sha(args.out / "adapter" / "entry.safetensors"),
    )
    if validate_loss:
        validate(args.steps)
    log("first_pass", disk_hits=stems.disk_hits, disk_writes=stems.disk_writes, **stems.stats())


def persistent_stems(folder, budget=1, disk_limit=2 * 2**30):
    """Extend the trainer LRU with immutable pass-one and optional teacher states.

    Each key contains the model-bound B20 folder, row token digest and sequence length.
    No trained pass or trainable coda output is eligible for storage.
    """
    import shutil
    import tempfile

    import mlx.core as mx
    from exl3_mlx import loop, stqtrain

    version = [stqtrain.ENGINE_SEMANTICS, sha(Path(loop.__file__)), mx.__version__, "24:36-stem1"]
    folder.mkdir(exist_ok=True, parents=True)

    class PersistentStems(loop.StemHostCache):
        disk_hits = 0
        disk_writes = 0

        def path(self, key):
            digest = hashlib.sha256(json.dumps([version, key]).encode()).hexdigest()
            return folder / digest

        def get(self, key):
            rec = super().get(key)
            if rec is not None:
                return rec
            root = self.path(key)
            if not root.exists():
                return None
            path = root / "first.safetensors"
            if (root / "receipt").read_text() != root.name + " " + sha(path):
                raise ValueError("Corrupt DeepSeek first pass cache")
            data = mx.load(str(path))
            rec = {
                "s0_h": None,
                "s0_pre": None,
                "sel_p0": None,
                "teacher_h": None,
                "teacher_pre": None,
            }
            rec.update({k: loop._mx_to_host(x) for k, x in data.items()})
            super().put(key, rec)
            self.disk_hits += 1
            return rec

        def put(self, key, rec):
            stored = super().put(key, rec)
            root = self.path(key)
            size = loop._stem_rec_bytes(rec) + 16384
            if not stored or root.exists() or shutil.disk_usage(folder).free < 3 * 2**30 + size:
                return stored
            if (
                size + sum(p.stat().st_size for p in folder.glob("*/first.safetensors"))
                > disk_limit
            ):
                return stored
            staged = Path(tempfile.mkdtemp(dir=folder))
            path = staged / "first.safetensors"
            data = {k: loop._host_to_mx(v) for k, v in rec.items() if v is not None}
            mx.save_safetensors(str(path), data)
            (staged / "receipt").write_text(root.name + " " + sha(path))
            staged.rename(root)
            self.disk_writes += 1
            return stored

    return PersistentStems(budget)
