"""DeepSeek Flash 1017 final-layer SFT scoring, independent of generation runtimes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .deepseek_data import ENCODING, Encoder, check_overlap, prepare_dataset, verify_receipt
from .telemetry import json_file

META = ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json")
FORMAT = "exl3-mlx-deepseek-short-text-v1"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(root):
    return {k: sha(root / k) for k in META}


def _pack_file(root, kind, layer):
    path = root / f"model-{kind}-{layer}.safetensors"
    return path if path.is_file() else root / f"model-{kind}-{layer:02d}.safetensors"


def suffix_identity(root):
    # The scorer can use a minimal view. Hash all tensors it will actually load.
    return {
        p.name: sha(p)
        for p in [
            root / "model-globals.safetensors",
            _pack_file(root, "trunk", 39),
            _pack_file(root, "layer", 39),
        ]
    }


def prefix_identity(root):
    # Guard against pack layout and Engram swaps without reading hundreds of GiB.
    # This is not full content authentication of the prefix.
    files = {
        f"{kind}{i}": _pack_file(root, kind, i) for i in range(39) for kind in ("layer", "trunk")
    }
    bank = [root / f"engram-model-000{i}-of-00048.safetensors" for i in (47, 48)]
    manifest = {}
    if all(p.is_file() for p in bank):
        files.update({p.name: p for p in bank})
    else:
        for name in (
            "engram/engram-manifest.json",
            "engram-token-map.u32",
            "engram-token-map.u32.json",
        ):
            manifest[name] = sha(root / name)
        for i in (1, 14):
            name = f"engram/engram-L{i}.bin"
            files[name] = root / name
    for name, path in files.items():
        size = path.stat().st_size
        h = hashlib.sha256()
        with path.open("rb") as f:
            for at in (0, size // 2, max(0, size - 65536)):
                f.seek(at)
                h.update(f.read(65536))
        manifest[name] = [size, h.hexdigest()]
    return manifest


def row_key(ex):
    return hashlib.sha256(
        json.dumps([ex.cache_key, ex.labels], separators=(",", ":")).encode()
    ).hexdigest()


def receipt(out, ds):
    rows = ds.train + ds.val
    return dict(
        train=[row_key(x) for x in ds.train],
        validation=[row_key(x) for x in ds.val],
        states={
            k: sha(out / "states" / k / "state.safetensors") for k in {x.cache_key for x in rows}
        },
    )


def row(ex, entry):
    begin = next((i for i, x in enumerate(ex.labels) if i and x != -100), None)
    if begin is None or ex.labels[begin:] != ex.input_ids[begin:]:
        raise ValueError("DeepSeek scoring requires one contiguous supervised completion")
    return dict(entry=entry, input_ids=ex.input_ids, loss_start=begin)


def checked_adapter(folder, root, cfg):
    meta = json_file(folder / "adapter_config.json", {})
    if (
        meta.get("format") != FORMAT
        or meta.get("adapter_layers") != [39]
        or meta.get("activation_mode") != "checkpoint"
        or meta.get("rank") != cfg.lora_rank
        or meta.get("alpha") != cfg.lora_alpha
        or meta.get("base_identity") != identity(root)
    ):
        raise ValueError("Use the exact training pack and LayerStream layer-39 DeepSeek adapter")
    if sha(folder / "adapter.safetensors") != meta.get("adapter_sha256"):
        raise ValueError("Adapter checksum mismatch")
    return meta


def tables(root, c, engram_rows):
    """Accept publisher containers or a verified release bank."""
    from .backends.deepseek_stq import _token_map

    paths = {
        1: root / "engram-model-00047-of-00048.safetensors",
        14: root / "engram-model-00048-of-00048.safetensors",
    }
    if all(p.is_file() for p in paths.values()):
        return engram_rows.SushiContainer(paths, c), _token_map(root, c), engram_rows.hash_layout(c)
    if (root / "engram" / "engram-manifest.json").is_file():
        try:
            bank = engram_rows.ReleaseTables(root, c)
            return bank, engram_rows.load_token_map(root, c), bank.layout
        except FileNotFoundError as e:
            raise ValueError(
                f"Missing Engram table or token map {e.filename}. Use saved states or stage the full pack."
            ) from e
    raise ValueError("New rows require both Engram containers or a complete release Engram bank")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _verify_state(file, n, c):
    """Check the ratio-one layer 39 state before passing it to MLX kernels."""
    from safetensors import safe_open

    span = 8 * c.get("candidate_block_size", 8)
    layout = {
        "h": ("BF16", [1, n, c["hc_mult"], c["hidden_size"]]),
        "pre": ("F32", [1, n, c["hc_mult"]]),
        "kv0": ("BF16", [1, n, c["head_dim"]]),
        "kv1": ("BF16", [1, n, c["index_head_dim"]]),
        "kv2": ("I32", [1, n, min(c["index_topk"], n)]),
        "kv3": ("U8", [1, n, (n + span - 1) // span]),
    }
    with safe_open(str(file), framework="np") as f:
        if set(f.keys()) != set(layout):
            raise ValueError("Incomplete DeepSeek evaluation tensors")
        for key, (dtype, shape) in layout.items():
            field = f.get_slice(key)
            if field.get_dtype() != dtype or field.get_shape() != shape:
                raise ValueError(f"Incompatible DeepSeek evaluation tensor {key}")
        selected = f.get_tensor("kv2")[0]
        if (selected < -1).any() or (selected > np.arange(n)[:, None]).any():
            raise ValueError("Invalid DeepSeek causal attention indices")


class _EvaluationStates:
    """Immutable, run-local teacher-forced inputs. Never use these for generation."""

    def __init__(self, run, c, record, meta, quota_gb):
        self.root = run / "deepseek_eval_states"
        if self.root.is_symlink():
            raise ValueError("Refusing a linked DeepSeek evaluation cache")
        self.config = c
        self.quota = int(quota_gb * 2**30)
        if not record.get("prefix") or not meta.get("engine_semantics"):
            raise ValueError("Missing DeepSeek prefix or engine identity")
        self.binding = _digest(
            dict(
                format="deepseek-teacher-forced-v1",
                boundary=39,
                encoding=ENCODING,
                engine=meta["engine_semantics"],
                model=meta["base_identity"],
                prefix=record["prefix"],
                suffix=record["suffix"],
            )
        )

    def _entry(self, ex):
        identity = dict(binding=self.binding, row=row_key(ex), length=len(ex.input_ids) - 1)
        return self.root / _digest(identity), identity

    def lookup(self, ex):
        path, expected = self._entry(ex)
        if path.is_symlink():
            raise ValueError("Refusing a linked DeepSeek state")
        if not path.exists():
            return None
        file = path / "state.safetensors"
        receipt_file = path / "receipt.json"
        if file.is_symlink() or receipt_file.is_symlink() or not file.is_file():
            raise ValueError("Incomplete or linked DeepSeek evaluation state")
        receipt = json_file(receipt_file, {})
        if receipt.get("identity") != expected or receipt.get("sha256") != sha(file):
            raise ValueError("DeepSeek evaluation state identity or checksum mismatch")
        _verify_state(file, expected["length"], self.config)
        return path

    def publish(self, ex, arrays, writer):
        import fcntl

        from .trainer import _atomic_write_json

        self.root.mkdir(mode=0o700, exist_ok=True)
        path, identity = self._entry(ex)
        # Serialize quota accounting and publication, never the prefix computation.
        fd = os.open(self.root / ".writer.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            existing = self.lookup(ex)
            if existing:
                return existing
            used = sum(
                f.stat().st_size
                for folder in (self.root, self.root.parent / "states")
                for f in folder.glob("*/*")
                if f.is_file()
            )
            if used + sum(a.nbytes for a in arrays.values()) > self.quota:
                raise OSError("DeepSeek evaluation state exceeds disk quota")
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                stage = Path(tmp)
                file = stage / "state.safetensors"
                writer.save_safetensors(file, arrays)
                _verify_state(file, identity["length"], self.config)
                receipt_file = stage / "receipt.json"
                _atomic_write_json(receipt_file, dict(identity=identity, sha256=sha(file)))
                if used + file.stat().st_size + receipt_file.stat().st_size > self.quota:
                    raise OSError("DeepSeek evaluation state exceeds disk quota")
                os.rename(stage, path)
        return path


def evaluate(run, job, cfg, request, update, sampler):
    from .backends.deepseek_stq import _state, _view

    if request.get("checkpoints") not in (None, ["final"]) or int(request.get("generate", 0)):
        raise ValueError("DeepSeek supports final adapter scoring with generation off")
    limit = int(request.get("limit", 32))
    if not 1 <= limit <= 10000:
        raise ValueError("Choose 1–10000 rows")
    root = Path(request.get("model_dir") or cfg.model).expanduser().resolve()
    folder = run / "exported_adapters" / "deepseek"
    meta = checked_adapter(folder, root, cfg)
    raw = json.loads((root / "config.json").read_text())
    c = raw.get("text_config", raw)
    record = json_file(run / "deepseek_states.json", {})
    if not isinstance(record, dict) or record.get("encoding") != ENCODING:
        raise ValueError(
            "Missing native DeepSeek receipt. Legacy validation cannot be reinterpreted safely."
        )
    tokenizer = Encoder(root)
    ds = prepare_dataset(
        cfg.data, tokenizer, val_data_path=cfg.val_data, max_seq_len=cfg.max_seq_len, seed=cfg.seed
    )
    verify_receipt(record, ds, row_key)
    if record.get("suffix") != suffix_identity(root):
        raise ValueError("The final DeepSeek layer or output weights changed")
    test = request.get("dataset")
    selected = ds.val[:limit]
    dropped = ds.dropped_overlong
    if test:
        held = prepare_dataset(
            test, tokenizer, split_validation=False, max_seq_len=cfg.max_seq_len, seed=cfg.seed
        )
        check_overlap(ds.train + ds.val, held.train)
        selected = held.train[:limit]
        dropped = held.dropped_overlong
    if not selected:
        raise ValueError("No scoreable held-out examples. Supply a separate SFT dataset.")
    saved = _EvaluationStates(run, c, record, meta, cfg.cache.disk_quota_gb)
    entries = {}
    pending = {}
    for ex in selected:
        key = ex.cache_key
        path = run / "states" / key
        expected = record.get("states", {}).get(key)
        if expected and (path / "state.safetensors").is_file():
            if sha(path / "state.safetensors") != expected:
                raise ValueError("DeepSeek state checksum mismatch")
            entries[key] = path
        elif (cached := saved.lookup(ex)) is not None:
            entries[key] = cached
        else:
            pending[key] = ex
    reused = sum(x.cache_key in entries for x in selected)
    try:
        import mlx.core as mx
        from exl3_mlx import stqtrain as engine
        from exl3_mlx.precision import require_tier_a
        from exl3_mlx.prefix import engram_rows, producer, writer
    except ImportError as e:
        raise ImportError(
            "Set PYTHONPATH to the compatible mlx-stq-trainer/src checkout before starting Studio or the CLI"
        ) from e
    if meta.get("engine_semantics") != engine.ENGINE_SEMANTICS:
        raise ValueError("DeepSeek engine semantics changed")
    budget = (cfg.target_memory_gb or 24) - (
        4 if cfg.reserve_memory_gb is None else cfg.reserve_memory_gb
    )
    if budget <= 0:
        raise ValueError("No memory after reserve")
    mx.set_memory_limit(int(budget * 2**30))
    mx.set_cache_limit(64 << 20)
    mx.reset_peak_memory()
    require_tier_a()

    def memory():
        return dict(
            active_memory_gb=mx.get_active_memory() / 2**30,
            peak_memory_gb=mx.get_peak_memory() / 2**30,
            memory_limit_gb=budget,
        )

    sampler.device_sample = memory

    def check(*_):
        if mx.get_peak_memory() > budget * 2**30:
            raise MemoryError("DeepSeek evaluation exceeded MLX budget")

    class LastBlock(engine.Model):
        def load_row(self, entry, n, comp=None):
            return _state(mx, entry, n)

    with tempfile.TemporaryDirectory(dir=job) as tmp:
        view = Path(tmp)
        _view(root, view, last_only=not pending)
        if pending:
            update(phase="preparing new rows", total=len(pending), done=0)
            bank, token_map, layout = tables(root, c, engram_rows)
            if record.get("prefix") != prefix_identity(root):
                raise ValueError("Frozen prefix or Engram identity mismatch")
            prefix = producer.MlxPrefixProducer(
                view,
                c,
                globals_path=str(view / "model-globals.safetensors"),
                engram_source=bank,
                token_map=token_map,
                layout=layout,
                boundary=39,
            )
            for i, (key, ex) in enumerate(pending.items()):
                hs, pres, states = prefix.run(
                    [ex.input_ids[:-1]], log=lambda _: None, on_layer=check
                )
                arrays = prefix.entry_state(hs[0], pres[0], states[0])
                entries[key] = saved.publish(ex, arrays, writer)
                del hs, pres, states, arrays
                update(done=i + 1)
            del prefix, bank
            mx.clear_cache()
        model = LastBlock(view, layers=(39,), boundary=39)
        sites = ("wq_a", "wo_b")
        scale = cfg.lora_alpha / cfg.lora_rank
        base = engine.init_lora(model.weights, model.layers, sites, cfg.lora_rank, cfg.seed)
        tuned = engine.tensors_to_lora(
            engine.load_tensors(folder / "adapter.safetensors"), model.layers, sites
        )
        check()
        scores = {}
        questions = [dict(id=x.example_id) for x in selected]
        for label, adapter in (("base", base), ("final", tuned)):
            update(phase=label, total=len(selected), done=0)
            total = count = 0
            for i, ex in enumerate(selected):
                sample = row(ex, entries[ex.cache_key])
                values = -np.asarray(model.logprob(sample, adapter, scale), dtype=np.float64)
                check()
                if (
                    values.size != len(ex.input_ids) - sample["loss_start"]
                    or not np.isfinite(values).all()
                ):
                    raise ValueError("Invalid supervised token scores")
                total += float(values.sum())
                count += values.size
                questions[i][label] = float(values.mean())
                update(done=i + 1)
            scores[label] = dict(nll=total / count, supervised_tokens=count)
    scores["final"]["sha256"] = meta["adapter_sha256"]
    return dict(
        deepseek=True,
        scores=scores,
        questions=questions,
        rows=len(selected),
        reused=reused,
        newly_cached=len(pending),
        dropped=dropped,
        dataset=test or "Validation",
        overlap=False,
        peak_gib=memory()["peak_memory_gb"],
        digest=hashlib.sha256("".join(row_key(x) for x in selected).encode()).hexdigest(),
    )
