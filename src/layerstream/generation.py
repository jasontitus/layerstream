"""Local greedy decoding with reusable frozen histories and adapter-specific answers.

An edge contains the boundary tensor after consuming exactly one generated
token. The prompt root contains the entire prefill. No label or reference
completion is used to choose, verify or extend a trajectory.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path


def digest(*values):
    return hashlib.sha256(
        json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def model_identity(backend, cfg):
    streamer = backend.streamer
    root = streamer.model_dir.resolve()
    files = set(streamer.weight_map.values())
    files.update(p.name for p in root.iterdir() if p.suffix in (".bin", ".safetensors", ".json"))
    stamps = {}
    for f in sorted(files):
        p = root / f
        if p.is_file():
            st = p.stat()
            stamps[f] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
    return digest(
        "mlx-greedy-v1",
        str(root),
        streamer.config,
        streamer.weight_map,
        stamps,
        cfg.boundary_layer,
        cfg.quant_mode,
        cfg.rco_target_bpw,
        version("mlx"),
        version("mlx-lm"),
    )


def supports(backend, cfg):
    return (
        backend.name == "mlx"
        and (
            getattr(backend, "_layer_kw_qwen4", False)
            or getattr(getattr(backend, "spec", None), "model_type", "") in {"llama", "qwen2"}
            or getattr(getattr(backend, "spec", None), "model_type", "").startswith("inkling2_loop")
        )
        and cfg.objective == "sft"
        and not cfg.train_full_suffix
        and cfg.eval.temperature == 0
    )


def prompt_ids(row, tok, direct=False):
    start = next((i for i, label in enumerate(row.labels) if label != -100), len(row.input_ids))
    if not start or not row.prompt_text.strip():
        raise ValueError("Generating answers needs a nonempty prompt")
    ids = row.input_ids[:start]
    # Close an empty reasoning block only in explicit direct answer mode.
    if (
        direct
        and getattr(tok, "qwen4", False)
        and row.prompt_text.endswith("<|im_start|>assistant\n<think>")
    ):
        ids = [*ids, *tok.encode("</think>")]
    return ids


@dataclass
class Question:
    prompt_text: str
    response_text: str | None
    input_ids: list[int]
    cache_key: str
    labels: tuple = ()


def answer_bank(path, tok, max_seq_len):
    """Read an independent bank without requiring or tokenizing a reference."""
    from .data import _extract_sft_pair, _qwen4_pair, _read_raw_records

    rows = []
    dropped = 0
    for rec in _read_raw_records(Path(path).expanduser()):
        if not isinstance(rec, dict):
            raise ValueError("Each question must be a JSON object")
        if "prompt" in rec and "completion" not in rec:
            text, expected = rec["prompt"], rec.get("answer")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each question needs a nonempty prompt")
            if expected is not None and not isinstance(expected, str):
                raise ValueError("Optional reference answers must be strings")
            prompt = text
            if getattr(tok, "qwen4", False):
                prompt, _ = _qwen4_pair(
                    [dict(role="user", content=text), dict(role="assistant", content="")]
                )
        elif "messages" in rec and getattr(tok, "qwen4", False):
            prompt, expected = _qwen4_pair(rec["messages"])
        else:
            prompt, expected, _ = _extract_sft_pair(rec)
        if not prompt.strip():
            raise ValueError("Each question needs a nonempty prompt")
        ids = tok.encode(prompt)
        if tok.bos_token_id is not None and ids[:1] != [tok.bos_token_id]:
            ids.insert(0, tok.bos_token_id)
        row = Question(prompt, expected, ids, digest(ids))
        if len(prompt_ids(row, tok, direct=True)) > max_seq_len:
            dropped += 1
        else:
            rows.append(row)
    return rows, dropped


class Store:
    """Private, immutable, checksum-bound files. Publish new histories atomically."""

    def __init__(self, root, model, quota, stats):
        self.root = Path(root) / "generation-v1"
        if self.root.is_symlink():
            raise ValueError("Generation cache must be a private directory")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.model = model
        self.stats = stats
        self.limit = int(quota * 2**30)
        self.refresh()

    def refresh(self):
        self.entries = {f.name for f in self.root.glob("*.bin")}
        self.used = sum((self.root / name).stat().st_size for name in self.entries)
        self.used += sum(f.stat().st_size for f in self.root.parent.glob("pack_*.bin"))

    def answer(self, key, variant, stop, limit):
        complete = self.get(("complete", key, variant, stop))
        if complete is not None:
            return complete
        # A greedy answer clipped at a higher cap also covers shorter previews.
        # Search in memory to avoid one disk lookup per possible token count.
        for cap in range(limit, 129):
            partial = ("partial", key, variant, stop, cap)
            if self.path(partial).name in self.entries:
                return self.get(partial)
        return None

    def path(self, key):
        return self.root / (digest(self.model, key) + ".bin")

    def get(self, key):
        path = self.path(key)
        if not path.exists():
            return None
        if path.is_symlink() or path.stat().st_size > min(self.limit, 2**30):
            raise ValueError("Invalid generation cache entry")
        with path.open("rb") as f:
            checksum = f.read(32)
            data = f.read()
        h = hashlib.sha256(path.name.encode())
        h.update(data)
        if h.digest() != checksum:
            raise ValueError("Generation cache checksum mismatch. Use a fresh cache directory.")
        return data

    def put(self, key, data):
        path = self.path(key)
        if path.exists():
            return
        size = len(data) + 32
        if (
            self.used + size > self.limit
            or size > 2**30
            or shutil.disk_usage(self.root).free < size + 256 * 2**20
        ):
            raise OSError(
                "Insufficient generation cache space. Reduce the bank or raise the disk quota."
            )
        h = hashlib.sha256(path.name.encode())
        h.update(data)
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(h.digest())
                f.write(data)
                f.close()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        self.used += size
        self.entries.add(path.name)
        self.stats["bytes_written"] += size

    def read(self, key):
        import mlx.core as mx

        data = self.get(key)
        if data is None:
            return None
        return mx.load(io.BytesIO(data), format="safetensors")

    def write(self, key, arrays):
        import mlx.core as mx

        buf = io.BytesIO()
        mx.save_safetensors(buf, arrays)
        self.put(key, buf.getbuffer())


@dataclass
class Branch:
    prompt: list
    root: str
    suffix: list
    tokens: list = field(default_factory=list)
    frozen: list = field(default_factory=list)
    consumed: int = 0
    h: object = None

    @property
    def key(self):
        return ("boundary", self.root, self.tokens)


def _mask(backend, h):
    # The first pass consumes the entire prompt. Attention must be causal at
    # every dense layer, including the KV snapshots saved for later branches.
    if getattr(backend, "_layer_kw_qwen4", False) or h.shape[1] == 1:
        return None
    from mlx_lm.models.base import create_attention_mask

    return create_attention_mask(h)


class Session:
    def __init__(self, backend, cfg, tok, update=lambda **kw: None):
        self.b, self.cfg, self.tok, self.update = backend, cfg, tok, update
        self.stats = dict(
            questions=0, hits=0, misses=0, prefix_passes=0, answer_hits=0, bytes_written=0
        )
        self.store = Store(
            cfg.output_dir if cfg.require_cache else cfg.cache.cache_dir,
            model_identity(backend, cfg), cfg.cache.disk_quota_gb, self.stats,
        )
        eos = backend._mlx_cfg.get("eos_token_id")
        self.stop = set(eos if isinstance(eos, list) else [eos])
        self.stop.add(tok.eos_token_id)
        self.stop.discard(None)
        self.group = max(1, min(32, int((backend.usable_limit_gb - 4) * 2)))

    def progress(self, **kw):
        self.update(generation=dict(self.stats), **kw)

    def _sweep(self, branches):
        """Load each frozen layer once for the outstanding prompts or continuations."""
        from .mlx_snapshot import flatten, restore

        b, mx = self.b, self.b.mx
        if not b.streamer.has_local_prefix_shards(b.boundary_layer):
            raise ValueError("An unseen history requires the frozen model shards")
        self.stats["prefix_passes"] += 1
        emb = b._load_embedding_only()
        work = []
        for q in branches:
            # When a new answer diverges, replay its already verified tokens
            # from the prompt snapshot in one layer sweep. Preserve token order.
            pieces = [[t] for t in q.tokens[q.consumed :]] if q.tokens else [q.prompt]
            inputs = [mx.array([ids], dtype=mx.int32) for ids in pieces]
            hidden = [emb(ids) for ids in inputs]
            if b._has_hc_mixer and b._hc_count > 1:
                hidden = [mx.tile(h, (1, 1, b._hc_count)) for h in hidden]
            mx.eval(hidden)
            work.append((q, inputs, hidden))
        del emb
        predecode = (
            getattr(b, "prefix_stq_gb", 0) > 0
            and len(work) >= 4
            and sum(len(q.prompt) for q, _, _ in work if not q.tokens) >= 256
        )
        for i in range(b.boundary_layer):
            layer = b._load_single_layer(i)
            if predecode:
                self.stats["decoded_prefix_bytes_peak"] = max(
                    self.stats.get("decoded_prefix_bytes_peak", 0), b._cache_routed_layer(layer)
                )
            for q, inputs, hidden in work:
                key = ("prompt", q.root, i)
                if i == len(q.frozen):
                    state = b._generation_cache(layer)
                    if q.tokens:
                        tensors = self.store.read(key)
                        if tensors is None:
                            raise ValueError("Generation prompt snapshot is incomplete")
                        restore(state, tensors)
                        del tensors
                    q.frozen.append(state)
                state = q.frozen[i]
                for j, ids in enumerate(inputs):
                    h = b._call_decoder_layer(
                        layer, hidden[j], _mask(b, hidden[j]), input_ids=ids, cache=state
                    )
                    mx.eval(h)
                    hidden[j] = h
                if not q.tokens:
                    self.store.write(key, flatten(state))
            del layer
            b._check_memory_limit("generation prefix")
            if i % 4 == 0:
                self.progress(phase=f"Frozen layers {i + 1}/{b.boundary_layer}")
        for q, _, hidden in work:
            q.h = hidden[-1]
            q.consumed = len(q.tokens)
            self.store.write(q.key, {"h": q.h})

    def _inkling_decode(self, branches, limit, on_tokens):
        """Replay the native recurrent prefix on misses, keeping every residual stream.

        A complete boundary is required for the suffix's relative attention.
        Never supply a validation completion or a hidden state from another history.
        """
        b, mx = self.b, self.b.mx
        active = branches
        # One batch, one model. Release the frozen modules before loading
        # another adapter. Keep six GiB available for workspaces and streaming.
        recurrent_layers = {}
        for step in range(limit):
            missing = []
            for q in active:
                saved = self.store.read(q.key)
                if saved is None:
                    missing.append(q)
                    self.stats["misses"] += 1
                else:
                    q.h = saved["h"]
                    self.stats["hits"] += 1
            if missing:
                self.stats["prefix_passes"] += 1
                rows = [q.prompt + q.tokens for q in missing]
                self.progress(phase=f"Inkling prefix for token {step + 1}/{limit}")
                for i, h in b.inkling.prefill(rows, b, recurrent_layers=recurrent_layers):
                    missing[i].h = h
                    self.store.write(missing[i].key, {"h": h})
                self.stats["resident_recurrent_layers"] = len(recurrent_layers)
            remaining = []
            for q in active:
                if q.h is None or q.h.shape != (1, len(q.prompt) + step, b.spec.boundary_width):
                    raise ValueError("Invalid Inkling frozen history dimensions")
                last = b._forward_container(q.h)[:, -1:, :]
                logits = b.lm_head_mod(last).astype(mx.float32)
                if not mx.all(mx.isfinite(logits)).item():
                    raise ValueError("Non-finite Inkling generation logits")
                q.tokens.append(int(mx.argmax(logits, axis=-1).item()))
                q.h = None
                if q.tokens[-1] not in self.stop:
                    remaining.append(q)
            b._check_memory_limit("Inkling generation")
            if on_tokens:
                on_tokens(branches)
            self.progress(phase=f"Generating token {step + 1}/{limit}")
            active = remaining
            if not active:
                break

    def _decode(self, branches, limit, on_tokens):
        b, mx = self.b, self.b.mx
        active = branches
        for step in range(limit):
            missing = []
            for q in active:
                cached = self.store.read(q.key)
                if cached is None:
                    missing.append(q)
                    self.stats["misses"] += 1
                else:
                    q.h = cached["h"]
                    if q.h.shape != (1, 1 if q.tokens else len(q.prompt), b.spec.boundary_width):
                        raise ValueError("Invalid frozen history dimensions")
                    self.stats["hits"] += 1
            if missing:
                self._sweep(missing)
            # Ragged lengths use independent attention/recurrent states. Share
            # the expensive output projection across the current questions.
            states = []
            for q in active:
                ids = mx.array([q.tokens[-1:] or q.prompt], dtype=mx.int32)
                h = q.h
                for layer, state in zip(b.container.blocks, q.suffix, strict=True):
                    h = b._call_decoder_layer(layer, h, _mask(b, h), input_ids=ids, cache=state)
                last = b.container.norm(h)[:, -1, :]
                mx.eval(last)
                states.append(last)
                q.h = None
            scores = b.container.head(mx.concatenate(states, axis=0)).astype(mx.float32)
            pred = mx.argmax(scores, axis=-1)
            if not mx.all(mx.isfinite(scores)).item():
                raise ValueError("Non-finite generation logits")
            remaining = []
            for q, t in zip(active, pred.tolist(), strict=True):
                q.tokens.append(t)
                if t not in self.stop and step + 1 < limit:
                    remaining.append(q)
                else:
                    q.frozen.clear()
                    q.suffix.clear()
            b._check_memory_limit("generation suffix")
            if on_tokens:
                on_tokens(branches)
            self.progress(phase=f"Generating token {step + 1}/{limit}")
            active = remaining
            if not active:
                break

    def generate(self, prompts, adapter_sha, limit, *, prepare=None, preview=None):
        """Return greedy token IDs in input order. Cache complete answers by actual adapter."""
        b = self.b
        if not 1 <= limit <= 128 or any(not ids for ids in prompts):
            raise ValueError("Use nonempty prompts and 1–128 output tokens")
        variant = (
            ("base",)
            if adapter_sha is None
            else (
                "tuned",
                adapter_sha,
                self.cfg.lora_rank,
                # CLI flags parse as floats, Python recipes may supply integers.
                float(self.cfg.lora_alpha),
                self.cfg.target_modules,
                self.cfg.freeze_readout_layers,
                *([self.cfg.lora_layers] if getattr(self.cfg, "lora_layers", None) else []),
            )
        )
        self.stats["questions"] += len(prompts)
        result = {}
        todo = {}
        for ids in prompts:
            key = digest(ids)
            if key in result or key in todo:
                continue
            cached = self.store.answer(key, variant, sorted(self.stop), limit)
            if cached is None and adapter_sha is not None and variant[3].is_integer():
                # Earlier Python runs wrote "8" where a CLI run wrote "8.0".
                legacy = (*variant[:3], int(variant[3]), *variant[4:])
                cached = self.store.answer(key, legacy, sorted(self.stop), limit)
            if cached is not None:
                tokens = json.loads(cached)
                if (
                    not isinstance(tokens, list)
                    or not tokens
                    or any(type(t) is not int or not 0 <= t < b.spec.vocab_size for t in tokens)
                ):
                    raise ValueError("Invalid cached answer")
                result[key] = tokens[:limit]
                self.stats["answer_hits"] += 1
            else:
                todo[key] = ids
        first = {digest(ids): i for i, ids in enumerate(prompts[:32])}

        def publish(branches):
            if preview:
                current = {q.root: q.tokens for q in branches}
                for key, index in first.items():
                    if tokens := current.get(key, result.get(key)):
                        preview(index, tokens, tokens[-1] in self.stop)

        publish([])
        if not todo:
            self.progress()
            return [result[digest(ids)] for ids in prompts]
        from .trainer import _cache_access

        with _cache_access(self.store.root.parent, False):
            self.store.refresh()
            self._generate_missing(
                todo, result, adapter_sha, variant, limit, prepare, publish if preview else None
            )
        self.progress()
        return [result[digest(ids)] for ids in prompts]

    def _generate_missing(self, todo, result, adapter_sha, variant, limit, prepare, publish):
        b = self.b
        if prepare:
            prepare()
        mode = b.container.training
        b.container.eval()
        b._set_adapters_enabled(adapter_sha is not None)
        try:
            items = list(todo.items())
            inkling = getattr(b, "inkling", None) is not None
            for i in range(0, len(items), self.group):
                batch = [
                    Branch(
                        ids,
                        key,
                        []
                        if inkling
                        else [b._generation_cache(layer) for layer in b.container.blocks],
                    )
                    for key, ids in items[i : i + self.group]
                ]
                if inkling:
                    self._inkling_decode(batch, limit, publish)
                else:
                    self._decode(batch, limit, publish)
                for q in batch:
                    result[q.root] = q.tokens
                    answer_key = (
                        ("complete", q.root, variant, sorted(self.stop))
                        if q.tokens[-1] in self.stop
                        else ("partial", q.root, variant, sorted(self.stop), limit)
                    )
                    self.store.put(answer_key, json.dumps(q.tokens).encode())
        finally:
            b._set_adapters_enabled(True)
            b.container.train(mode)
