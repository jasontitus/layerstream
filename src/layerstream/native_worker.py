"""Opt-in native desktop client. Run with python -m layerstream.native_worker."""

from __future__ import annotations

import argparse
import contextlib
import getpass
import hashlib
import http.client
import json
import multiprocessing
import os
import platform
import re
import shutil
import ssl
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import psutil

MIB = 1 << 20
GIB = 1 << 30
CHUNK = MIB
MAX_CONTROL = 2 * MIB
MAX_TRAIN = 128
MAX_VAL = 32
MAX_STEPS = 128
MAX_SEQUENCE = 4096
MAX_ADAPTER = 256 * MIB
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"}
SHA = re.compile("[a-f0-9]{64}")
NAME = re.compile("[A-Za-z0-9_.-]{1,96}")


def _name(value):
    if not isinstance(value, str) or not NAME.fullmatch(value) or value in (".", ".."):
        raise ValueError("Invalid worker, model or lease identifier")
    return value


def _number(value, lo, hi, integer=True):
    types = (int,) if integer else (int, float)
    if type(value) not in types or not lo <= value <= hi:
        raise ValueError(f"Expected a number in [{lo}, {hi}]")
    return value


def _json(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


def _read(path, limit=MAX_CONTROL):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Expected a bounded regular file")
    return path.read_bytes()


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _origin(raw):
    u = urlsplit(raw)
    if (u.scheme != "https" and not (u.scheme == "http" and u.hostname == "127.0.0.1")) or (
        not u.hostname
        or u.username is not None
        or u.password is not None
        or u.path not in ("", "/")
        or u.query
        or u.fragment
        or u.port == 0
    ):
        raise ValueError("Use an HTTPS origin or a 127.0.0.1 tunnel")
    return u


def _private(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or (
        os.name != "nt" and (s.st_uid != os.getuid() or s.st_mode & 0o077)
    ):
        raise PermissionError("Use an owner-only pairing file (chmod 600)")
    return _read(path, 16384)


def _protect(data, decrypt=False):
    """Use per-user Windows DPAPI. POSIX uses a private directory and mode 0600."""
    if os.name != "nt":
        return data
    import ctypes as c
    from ctypes import wintypes as w

    class Blob(c.Structure):
        _fields_ = [("size", w.DWORD), ("data", c.c_void_p)]

    buf = c.create_string_buffer(data)
    src = Blob(len(data), c.cast(buf, c.c_void_p))
    out = Blob()
    lib = c.windll.crypt32
    operation = lib.CryptUnprotectData if decrypt else lib.CryptProtectData
    if not operation(c.byref(src), None, None, None, None, 1, c.byref(out)):
        raise c.WinError()
    try:
        return c.string_at(out.data, out.size)
    finally:
        c.windll.kernel32.LocalFree(c.c_void_p(out.data))


def _pairing(raw):
    pair = json.loads(raw)
    _origin(pair["url"])
    _name(pair["name"])
    if not re.fullmatch("[A-Za-z0-9_-]{43}", pair["token"]):
        raise ValueError("Invalid pairing token")
    return {k: pair[k] for k in ("url", "name", "token")}


def _pair(root, args):
    if args.pair_file:
        data = json.loads(_private(args.pair_file))
        if args.name:
            data["name"] = args.name
    else:
        if not args.url or not args.name:
            raise ValueError("Supply --url and --name, or --pair-file")
        _origin(args.url)
        data = dict(url=args.url, name=args.name, token=getpass.getpass("Pairing token: ").strip())
    pair = _pairing(_json(data))
    fd, tmp = tempfile.mkstemp(dir=root)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_protect(_json(pair)))
        os.replace(tmp, root / "pairing")
    finally:
        Path(tmp).unlink(missing_ok=True)
    print("Saved private pairing for", pair["name"])


class LeaseLost(Exception):
    pass


class Client:
    """Reuse a connection for a burst of row downloads, separately per heartbeat thread."""

    def __init__(self, pair, ca=None):
        self.origin = _origin(pair["url"])
        self.token = pair["token"]
        self.name = pair["name"]
        self.context = ssl.create_default_context(cafile=ca)
        self._active = threading.local()

    @contextlib.contextmanager
    def request(self, method, path, body=None, headers=None):
        u = self.origin
        conn = getattr(self._active, "connection", None)
        if conn is not None and time.monotonic() - self._active.last_use > 15:
            conn.close()
            conn = None
        self._active.connection = None
        if conn is None and u.scheme == "https":
            conn = http.client.HTTPSConnection(u.hostname, u.port, timeout=30, context=self.context)
        elif conn is None:
            conn = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
        try:
            conn.request(
                method,
                "/v1/" + path,
                body,
                {
                    "Authorization": "Bearer " + self.token,
                    "Content-Type": "application/json"
                    if method == "POST"
                    else "application/octet-stream",
                    **(headers or {}),
                },
            )
            res = conn.getresponse()
            if res.status == 409:
                raise LeaseLost("Lease expired or cancelled")
            if res.status in (401, 403):
                raise ValueError("Broker authentication failed. Check the pairing.")
            if res.status not in (200, 206):
                raise ConnectionError(f"Broker rejected request (HTTP {res.status})")
            yield res
            if res.isclosed() and not res.will_close:
                self._active.connection = conn
                self._active.last_use = time.monotonic()
        finally:
            if self._active.connection is not conn:
                conn.close()

    def post(self, path, obj):
        with self.request("POST", path, _json(obj)) as res:
            reply = _reply(res)
            if path != "claim" and reply.get("ok") is not True:
                raise ValueError("Unexpected broker response")
            return reply

    def upload(self, prefix, name, path):
        with (
            path.open("rb") as f,
            self.request(
                "PUT",
                f"output/{prefix}/{_name(name)}",
                f,
                {"Content-Length": str(path.stat().st_size)},
            ) as res,
        ):
            if _reply(res).get("ok") is not True:
                raise ValueError("Broker did not confirm output")


def _reply(res):
    if res.status != 200 or res.length is None or not 0 < res.length <= MAX_CONTROL:
        raise ValueError("Invalid broker response length")
    data = json.loads(res.read())
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


class Store:
    """Single worker per private directory. Blob names are only SHA-256 hex."""

    def __init__(self, root, quota):
        self.root = root
        self.quota = quota
        self.verified = {}
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if root.resolve() != root:
            raise ValueError("Refusing linked worker cache")

    def inventory(self):
        return sorted(
            (
                p
                for p in self.root.iterdir()
                if re.fullmatch(r"[0-9a-f]{64}(?:\.part)?", p.name)
                and not p.is_symlink()
                and p.is_file()
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    def cached(self):
        return [p.name for p in self.inventory() if SHA.fullmatch(p.name)][:2048]

    def reserve(self, inputs):
        required = {}
        for name, blob in inputs.items():
            _name(name)
            sha = blob["sha256"]
            size = _number(blob["size"], 1, self.quota)
            if not SHA.fullmatch(sha) or required.setdefault(sha, size) != size:
                raise ValueError("Invalid content reference")
        total = sum(required.values())
        if total > self.quota:
            raise ValueError("Job exceeds download budget")
        files = self.inventory()
        old = [p for p in files if p.stem not in required]
        used = sum(p.stat().st_size for p in old)
        while old and used + total > self.quota:
            victim = old.pop()
            used -= victim.stat().st_size
            victim.unlink()
            self.verified.pop(victim.name, None)
        present = sum(min(p.stat().st_size, required[p.name]) for p in files if p.name in required)
        if shutil.disk_usage(self.root).free < total - present + 128 * MIB:
            raise ValueError("Insufficient free disk")

    @staticmethod
    def stamp(path):
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    def fetch(self, client, prefix, blob, check):
        sha = blob["sha256"]
        if not SHA.fullmatch(sha):
            raise ValueError("Invalid blob digest")
        size = _number(blob["size"], 1, self.quota)
        final = self.root / sha
        part = final.with_suffix(".part")
        if final.is_symlink() or part.is_symlink():
            raise ValueError("Refusing linked cache entry")
        check()
        if final.exists():
            if final.stat().st_size == size and (
                self.verified.get(sha) == self.stamp(final) or _digest(final) == sha
            ):
                part.unlink(missing_ok=True)
                final.touch()
                self.verified[sha] = self.stamp(final)
                return final
            final.unlink()
        start = part.stat().st_size if part.exists() else 0
        if start >= size:
            part.unlink()
            start = 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        with client.request("GET", f"input/{prefix}/{sha}", headers=headers) as res:
            if res.status == 200:
                start = 0
            elif res.status != 206 or not start:
                raise ValueError("Unexpected partial download")
            if res.length != size - start:
                raise ValueError("Incorrect download length")
            with part.open("ab" if start else "wb") as out:
                remaining = size - start
                while remaining:
                    check()
                    chunk = res.read(min(CHUNK, remaining))
                    if not chunk:
                        raise ConnectionError("Truncated download")
                    out.write(chunk)
                    remaining -= len(chunk)
        if part.stat().st_size != size or _digest(part) != sha:
            part.unlink(missing_ok=True)
            raise ValueError("Download integrity check failed")
        os.replace(part, final)
        self.verified[sha] = self.stamp(final)
        return final


# Strict supervised replay. Never deserialize an incoming RunConfig, checkpoint or pickle.
_TRIAL_INTS = dict(
    boundary_layer=(0, 4095),
    max_seq_len=(2, MAX_SEQUENCE),
    steps=(1, MAX_STEPS),
    seed=(0, 2**31 - 1),
    lora_rank=(1, 64),
    ce_chunk_tokens=(1, 4096),
    freeze_readout_layers=(0, 4095),
)
_TRIAL_FLOATS = dict(
    lora_alpha=(1e-6, 4096),
    learning_rate=(1e-10, 1),
    lora_dropout=(0, 0.9),
    weight_decay=(0, 1),
    warmup_ratio=(0, 1),
    max_grad_norm=(0, 100),
)


def _trial_spec(spec):
    from .config import VALID_CACHE_DTYPES, VALID_QUANTS

    if set(spec) != set(_TRIAL_INTS) | set(_TRIAL_FLOATS) | {
        "target_modules",
        "quant_mode",
        "cache_dtype",
    }:
        raise ValueError("Unexpected trial settings")
    for field, limits in _TRIAL_INTS.items():
        _number(spec[field], *limits)
    for field, limits in _TRIAL_FLOATS.items():
        _number(spec[field], *limits, integer=False)
    targets = spec["target_modules"]
    if (
        not isinstance(targets, list)
        or not 1 <= len(targets) <= len(TARGETS)
        or len(set(targets)) != len(targets)
        or not set(targets) <= TARGETS
    ):
        raise ValueError("Unsupported LoRA projection")
    if (
        spec["quant_mode"] not in VALID_QUANTS
        or spec["quant_mode"] in ("stq_175", "stq_270")
        or spec["cache_dtype"] not in VALID_CACHE_DTYPES
    ):
        raise ValueError("Unsupported cached trial precision")


def _dataset(model, spec, train, val, split_seed, cache):
    from .config import resolve_model_spec
    from .data import SimpleTokenizerAdapter, _ByteFallbackTokenizer, prepare_dataset
    from .quant_cache import CACHE_FORMAT_VERSION
    from .shards import SafetensorsShardStreamer
    from .trainer import _cache_binding

    model = Path(model)
    if not model.is_dir() or not (model / "config.json").is_file():
        raise ValueError("A local model pack is required")
    info = resolve_model_spec(str(model))
    if info.model_type.startswith("deepseek_v41") or spec["boundary_layer"] >= info.num_layers:
        raise ValueError("Unsupported model or boundary")
    tok = SimpleTokenizerAdapter.load(model, info.vocab_size)
    if isinstance(tok.impl, _ByteFallbackTokenizer):
        raise ValueError("A local tokenizer is required")
    if train is None:
        data = prepare_dataset(val, tok, max_seq_len=spec["max_seq_len"], split_validation=False)
        data.val, data.train = data.train, []
    else:
        data = prepare_dataset(
            train, tok, val_data_path=val, max_seq_len=spec["max_seq_len"], seed=split_seed
        )
    if (
        data.dropped_overlong
        or (train is not None and not 1 <= len(data.train) <= MAX_TRAIN)
        or not 1 <= len(data.val) <= MAX_VAL
    ):
        raise ValueError("Expected 1–128 training rows and 1–32 validation rows without truncation")
    prompts = set()
    for part in [data.train, data.val]:
        identities = {
            (tag, value)
            for ex in part
            for tag, value in (
                ("row", ex.cache_key),
                ("group", ex.group_id),
                ("prompt", ex.prompt_text.strip()),
            )
            if value
        }
        if prompts.intersection(identities):
            raise ValueError("Training and validation overlap")
        prompts.update(identities)
    # Submission needs the trainer's model identity without initializing a tensor runtime.
    backend = SimpleNamespace(streamer=SafetensorsShardStreamer(model), spec=info)
    identity = dict(
        format=CACHE_FORMAT_VERSION,
        binding=_cache_binding(backend, spec["boundary_layer"], cache),
    )
    rows, supervision = _supervision(data.train, data.val)
    return data, rows, identity, supervision


def _supervision(train, val):
    masks = []
    rows = {}
    for ex in train + val:
        masks.append((ex.cache_key, next(i for i, v in enumerate(ex.labels) if v != -100)))
        rows[ex.cache_key] = ex.seq_len
    return rows, hashlib.sha256(_json([len(train), masks])).hexdigest()


def _adapter_count(file, backend, rank):
    """Accept only complete, two-factor floating point LoRA adapter exports."""
    from safetensors import safe_open

    from .shards import read_safetensors_header

    if not file.is_file() or not 0 < file.stat().st_size <= MAX_ADAPTER:
        raise ValueError("Invalid candidate size")
    suffix = r"\.lora_([ab])" if backend == "mlx" else r"\.lora_([AB])\.weight"
    prefix = r"model\.layers\.[0-9]+\." if backend == "mlx" else r"base_model\.model\."
    pattern = re.compile("(" + prefix + r"[a-zA-Z0-9_.]+)" + suffix)
    pairs = {}
    with safe_open(str(file), framework="numpy") as tensors:
        header, _ = read_safetensors_header(file)
        for key in tensors.keys():
            match = pattern.fullmatch(key)
            if not match:
                raise ValueError("Expected native LoRA factors only")
            site, factor = match.groups()
            shape = header[key]["shape"]
            if (
                header[key]["dtype"] not in ("BF16", "F16", "F32")
                or len(shape) != 2
                or min(shape) < 1
                or shape[int(factor in ("a", "B"))] != rank
            ):
                raise ValueError("Invalid candidate dimensions")
            pairs.setdefault(site, set()).add(factor.lower())
    if not pairs or any(pair != {"a", "b"} for pair in pairs.values()):
        raise ValueError("Incomplete LoRA pairs")
    return 2 * len(pairs)


def _candidate(run, backend, cfg, questions):
    from .datasets import matches_question_bank

    status = json.loads(_read(run / "status.json"))
    original = status.get("suffix", {}).get("backend")
    if status.get("state") != "completed" or original != ("mlx" if backend == "mlx" else "torch"):
        raise ValueError("Evaluation requires a completed final adapter on its original backend")
    bank = json.loads(_read(run / "questions.json"))
    if not matches_question_bank(bank, questions):
        raise ValueError("Original validation bank changed")
    folder = run / "exported_adapters"
    path = folder / (
        "mlx_adapter/adapters.safetensors" if backend == "mlx" else "peft/adapter_model.safetensors"
    )
    if path.resolve() != path:
        raise ValueError("Expected a local final adapter")
    _adapter_count(path, backend, cfg.lora_rank)
    return _read(path, MAX_ADAPTER)


def _suffix(model, spec):
    """Derive all target filenames from the local trusted index, never from network data."""
    from .shards import SafetensorsShardStreamer, tensor_layer_index

    files = ["config.json", "model.safetensors.index.json"]
    for name in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        if (model / name).is_file():
            files.append(name)
            break
    if len(files) != 3 or not all((model / f).is_file() for f in files):
        raise ValueError("Staging requires local config, tokenizer JSON and shard index")
    hashes = {f: _digest(model / f) for f in files}
    streamer = SafetensorsShardStreamer(model)
    mapping = streamer.weight_map
    if any(
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,159}\.safetensors", f)
        or Path(f).is_reserved()
        for f in set(mapping.values())
    ):
        raise ValueError("Unsafe model index")
    keys = streamer.keys_for_non_layer("norm")
    keys += streamer.keys_for_non_layer("head") or streamer.keys_for_non_layer("embed")
    keys.extend(
        k
        for k in mapping
        if (idx := tensor_layer_index(k)) is not None and idx >= spec["boundary_layer"]
    )
    names = sorted({mapping[k] for k in keys})
    if not names or len(set(k.lower() for k in names)) != len(names):
        raise ValueError("Invalid shard selection")
    return names, hashes


def _staged_model(model, inputs, spec, work):
    weights = {k: v for k, v in inputs.items() if k.startswith("w")}
    if not weights:
        return model, inputs
    from safetensors import safe_open

    selected, hashes = _suffix(model, spec)
    manifest = json.loads(_read(inputs["manifest"]))
    metadata = manifest["weights"]
    if metadata["metadata"] != hashes or len(weights) != len(selected):
        raise ValueError("Local checkpoint metadata does not match")
    pins = model / "layerstream-sha256.json"
    expected = json.loads(_read(pins)) if pins.is_file() else None
    folder = work / "checkpoint"
    folder.mkdir()
    for f in hashes:
        dst = folder / f
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(model / f, dst)
    for i, name in enumerate(selected):
        src = weights[f"w{i}"]
        if metadata["digests"][i] != src.name or (
            expected is not None and expected.get(name) != src.name
        ):
            raise ValueError("Shard fingerprint mismatch")
        with safe_open(str(src), framework="numpy") as shard:
            if not shard.keys():
                raise ValueError("Empty weight shard")
        # Never write or overwrite files in the local model directory.
        os.link(src, folder / name)
    return folder, {k: v for k, v in inputs.items() if k not in weights}


def submit_trial(
    broker,
    run_dir,
    model,
    *,
    backend,
    memory_bytes,
    target_modules=None,
    lora_rank=None,
    lora_alpha=None,
    steps=None,
    seed=None,
    include_weights=False,
    evaluate_only=False,
    **optional,
):
    """Stage only the selected template's rows. Caller explicitly authorizes data sharing."""
    from .config import RunConfig
    from .data import _read_raw_records
    from .relay import _validate_receipt, validate_entry
    from .trainer import _cache_access

    _name(model)
    workspace = Path(broker.workspace).resolve()
    run = (workspace / Path(run_dir).expanduser()).resolve()
    if run.parent != workspace / "runs" or run.name.startswith("."):
        raise ValueError("Select a workspace run")
    cfg = RunConfig.load(run / "run_config.json")
    if (
        backend not in ("mlx", "cuda")
        or cfg.objective != "sft"
        or cfg.train_full_suffix
        or cfg.warmstart_from
        or not cfg.cache.cache_dir
        or cfg.boundary_layer is None
    ):
        raise ValueError("Use a standard LoRA SFT template with a retained cache")
    if type(evaluate_only) is not bool or (
        evaluate_only
        and any(x is not None for x in (steps, seed, lora_rank, lora_alpha, target_modules))
    ):
        raise ValueError("Use original adapter settings for evaluation")
    if type(include_weights) is not bool:
        raise ValueError("Explicitly select weight transfer")
    spec = {
        k: getattr(cfg, k) for k in (*_TRIAL_INTS, *_TRIAL_FLOATS, "target_modules", "quant_mode")
    }
    spec["cache_dtype"] = cfg.cache.cache_dtype
    if lora_rank is not None:
        spec["lora_rank"] = _number(lora_rank, *_TRIAL_INTS["lora_rank"])
        spec["lora_alpha"] = cfg.lora_alpha * lora_rank / cfg.lora_rank
    if lora_alpha is not None:
        spec["lora_alpha"] = lora_alpha
    if steps is not None:
        spec["steps"] = steps
    if seed is not None:
        spec["seed"] = seed
    if target_modules is not None:
        spec["target_modules"] = (
            [t.strip() for t in target_modules.split(",")]
            if isinstance(target_modules, str)
            else list(target_modules)
        )
    _trial_spec(spec)

    def source(raw):
        path = (workspace / Path(raw).expanduser()).resolve()
        if path.suffix != ".jsonl" or not path.is_relative_to(workspace):
            raise ValueError("Use workspace JSONL data")
        _read(path, 4 * MIB)
        return path

    train = source(cfg.data)
    val = source(cfg.val_data) if cfg.val_data else None
    directory = workspace / Path(cfg.model).expanduser()
    cache = (workspace / Path(cfg.cache.cache_dir).expanduser()).resolve()
    with _cache_access(cache, True):
        data, rows, identity, supervision = _dataset(directory, spec, train, val, cfg.seed, cache)
        if json.loads(_read(cache / "binding.json")) != identity:
            raise ValueError("Template model and cache binding differ")
        files = json.loads(_read(cache / "source_files.json"))
        _validate_receipt(identity["binding"], files)
        index = json.loads(_read(cache / "index.json", 64 * MIB))
    if index["cache_dtype"] != spec["cache_dtype"] or index["format"] != identity["format"]:
        raise ValueError("Cache format mismatch")
    inputs = {}
    if evaluate_only:
        questions = data.val[: cfg.eval.max_eval_samples]
        rows, supervision = _supervision([], questions)
        inputs["candidate"] = _candidate(run, backend, cfg, questions)
        splits = [("val", questions, val or train)]
    else:
        splits = [("train", data.train, train), ("val", data.val, val or train)]
    for name, examples, source_file in splits:
        records = _read_raw_records(source_file)
        inputs[name] = b"".join(
            _json(records[int(e.example_id.split("_")[-1])]) + b"\n" for e in examples
        )
        if len(inputs[name]) > 4 * MIB:
            raise ValueError("Trial data exceeds 4 MiB per split")
    entries = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, key in enumerate(rows):
            item = index["entries"][key]
            validate_entry(key, item, spec["cache_dtype"])
            if not re.fullmatch(r"pack_[0-9]+\.bin", item["pack_file"]):
                raise ValueError("Invalid pack name")
            path = cache / item["pack_file"]
            if path.is_symlink():
                raise ValueError("Invalid pack link")
            out = Path(tmp) / "row"
            with path.open("rb") as f, out.open("wb") as dest:
                f.seek(_number(item["offset"], 0, path.stat().st_size))
                left = item["length"]
                while left:
                    buf = f.read(min(CHUNK, left))
                    if not buf:
                        raise ValueError("Incomplete pack")
                    dest.write(buf)
                    left -= len(buf)
            if _digest(out) != item["sha256"]:
                raise ValueError("Source row checksum mismatch")
            inputs[f"r{i}"] = broker.stage(out)
            entries[key] = {k: item[k] for k in ("key", "sha256", "length", "quant_meta")}
    manifest = dict(identity=identity, source_files=files, supervision=supervision, entries=entries)
    if include_weights:
        chosen, metadata = _suffix(directory, spec)
        if len(inputs) + len(chosen) + 1 > 512:
            raise ValueError("Too many shards and rows for one trial")
        digests = []
        for i, name in enumerate(chosen):
            src = directory / name
            if src.is_symlink():
                raise ValueError("Use regular local safetensors for checkpoint transfer")
            ref = broker.stage(src)
            if ref["sha256"] != files[name]:
                raise ValueError("Staged shard differs from producer receipt")
            inputs[f"w{i}"] = ref
            digests.append(ref["sha256"])
        manifest["weights"] = dict(metadata=metadata, digests=digests)
    inputs["manifest"] = _json(manifest)
    if len(inputs["manifest"]) > MAX_CONTROL:
        raise ValueError("Trial manifest exceeds 2 MiB")
    return broker.submit(
        kind="trial",
        model=model,
        spec=spec,
        inputs=inputs,
        memory_bytes=memory_bytes,
        backend=backend,
        **optional,
    )


def _link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _trial_reserve(backend, memory, physical):
    """Small MLX workers already advertise only currently available memory."""
    budget = memory / GIB
    if backend == "mlx" and physical >= 8 * GIB and 4 <= budget < 8:
        # Leave >=1 GiB of the available pool for host buffers and cap the
        # device at 4 GiB, preserving >=4 GiB of physical RAM for macOS/host.
        return max(1.0, budget - 4.0)
    return None


def _replay(job, inputs, work, model, backend, memory):
    from .config import CacheConfig, EvalConfig, RunConfig, resolve_model_spec
    from .relay import _validate_receipt, validate_entry
    from .trainer import LayerStreamTrainer, _cache_access

    spec = job["spec"]
    _trial_spec(spec)
    evaluating = "candidate" in inputs
    train, val = None, work / "val.jsonl"
    if not evaluating:
        train = work / "train.jsonl"
        _link(inputs["train"], train)
    _link(inputs["val"], val)
    manifest = json.loads(_read(inputs["manifest"]))
    files = manifest.get("source_files")
    _validate_receipt(manifest["identity"]["binding"], files)
    cache = work / "cache"
    cache.mkdir()
    # Create the local lock and authenticate missing prefix shards before strict replay.
    with _cache_access(cache, False):
        (cache / "binding.json").write_bytes(_json(manifest["identity"]))
        (cache / "source_files.json").write_bytes(_json(files))
        data, rows, identity, supervision = _dataset(model, spec, train, val, spec["seed"], cache)
    if manifest["identity"] != identity or manifest["supervision"] != supervision:
        raise ValueError("Local model, tokenizer or supervision differs")
    if set(manifest["entries"]) != rows.keys() or set(inputs) != (
        {"manifest", "candidate" if evaluating else "train", "val"}
        | {f"r{i}" for i in range(len(rows))}
    ):
        raise ValueError("Incomplete trial")
    entries = {}
    mode = spec["cache_dtype"]
    width = resolve_model_spec(str(model)).boundary_width
    for i, (key, seq) in enumerate(rows.items()):
        # Position comes from retokenized examples, never from a remote path.
        item = manifest["entries"][key]
        validate_entry(key, item, mode)
        if item["quant_meta"]["shape"] != [seq, width]:
            raise ValueError("Cache shape differs from local sequence length or model boundary width")
        src = inputs[f"r{i}"]
        if src.name != item["sha256"] or src.stat().st_size != item["length"]:
            raise ValueError("Cache payload mismatch")
        name = f"pack_{i:04d}.bin"
        _link(src, cache / name)
        entries[key] = dict(
            key=key,
            sha256=src.name,
            quant_meta=item["quant_meta"],
            length=item["length"],
            pack_file=name,
            offset=0,
        )
    (cache / "index.json").write_bytes(
        _json(dict(format=identity["format"], cache_dtype=mode, entries=entries))
    )
    cfg = RunConfig(
        model=str(model),
        data=str(train or val),
        val_data=str(val),
        output_dir=str(work / "result"),
        **{k: v for k, v in spec.items() if k != "cache_dtype"},
        backend="mlx" if backend == "mlx" else "torch",
        objective="sft",
        batch_size=1,
        grad_accum_steps=1,
        require_cache=True,
        phone_gradient=False,
        tracker="jsonl",
        cache=CacheConfig(cache_dir=str(cache), cache_dtype=mode, stem_ram_cache_gb=0),
        save_every_steps=spec["steps"],
        save_total_limit=1,
        target_memory_gb=memory / GIB,
        reserve_memory_gb=_trial_reserve(backend, memory, psutil.virtual_memory().total),
        eval=EvalConfig(
            engine="builtin", eval_every_steps=spec["steps"], max_eval_samples=len(data.val)
        ),
    )
    # This immutable job was fully retokenized above. MLX processes unpadded
    # rows, so the longest actual row is the exact bound for this worker.
    if backend == "mlx":
        cfg.max_seq_len = max(rows.values())
    trainer = LayerStreamTrainer(cfg)
    plan = trainer.compute_plan(data)
    if plan.training_peak_gb > min(
        plan.usable_compute_gb, memory / GIB, trainer.hardware.accelerator_free_gb
    ):
        raise ValueError("Local fit check failed")
    if evaluating:
        cfg.pin_suffix_layers = plan.pinned_suffix_layers
        return _evaluate(cfg, backend, inputs["candidate"], identity, data.val, work)
    status = trainer.run()
    if status["state"] != "completed" or status["step"] != spec["steps"]:
        raise RuntimeError("Incomplete trial")
    peft = trainer.export_root / "peft"
    adapter = peft / "adapter_model.safetensors"
    if not 0 < adapter.stat().st_size <= MAX_ADAPTER:
        raise ValueError("Adapter exceeds limit")
    config = json.loads(_read(peft / "adapter_config.json"))
    config["base_model_name_or_path"] = job["model"]
    result = status["latest_val"]
    bank = json.loads(_read(trainer.out_dir / "questions.json"))
    metrics = dict(loss=result["nll"], steps=status["step"])
    report = dict(
        adapter_config=config, bank_id=bank["id"], questions=result["questions"], **metrics
    )
    (work / "report").write_bytes(_json(report))
    os.replace(adapter, work / "adapter")
    return metrics


def _evaluate(cfg, backend, candidate, identity, questions, work):
    """Isolated validation. No training loop, checkpoint reader or optimizer restoration."""
    from .backends import create_backend
    from .datasets import question_bank
    from .quant_cache import PackedBoundaryCache

    count = _adapter_count(candidate, backend, cfg.lora_rank)
    path = work / "candidate.safetensors"
    _link(candidate, path)
    cache = PackedBoundaryCache(
        cfg.cache.cache_dir, identity["binding"], cache_dtype=cfg.cache.cache_dtype, require_cache=True
    )
    for item in questions:
        cache.get_bf16_u16(item.cache_key, verify_checksum=True)
    engine = create_backend(
        cfg.backend,
        cfg.model,
        target_memory_gb=cfg.target_memory_gb,
        reserve_memory_gb=cfg.reserve_memory_gb,
    )
    engine.setup_suffix(cfg.boundary_layer, cfg)
    (engine.container if backend == "mlx" else engine.causal_lm).eval()
    audit = engine.warmstart_weights(path)
    if audit.get("copied", audit.get("copied_tensors")) != count or any(
        value for key, value in audit.items() if key.startswith("skipped")
    ):
        raise ValueError("Incomplete candidate load")
    base, tuned = [
        engine.evaluate_nll(
            questions,
            cache,
            chunk_tokens=cfg.ce_chunk_tokens,
            adapter_enabled=enabled,
            track_questions=True,
        )
        for enabled in (False, True)
    ]
    if any(
        len(score["questions"]) != len(questions) or score["supervised_tokens"] <= 0
        for score in (base, tuned)
    ):
        raise ValueError("Incomplete question scores")
    metrics = dict(
        base_nll=base["nll"], tuned_nll=tuned["nll"], delta_nll=round(tuned["nll"] - base["nll"], 6)
    )
    bank = question_bank([], questions)
    report = dict(
        bank_id=bank["id"],
        candidate_sha256=candidate.name,
        questions=[
            dict(
                id=q["id"],
                base_nll=b["nll"],
                tuned_nll=t["nll"],
                base_exact=b["exact"],
                tuned_exact=t["exact"],
            )
            for q, b, t in zip(bank["rows"], base["questions"], tuned["questions"])
        ],
        **metrics,
    )
    (work / "report").write_bytes(_json(report))
    return metrics


def _run_child(work, job, inputs, model, backend, budget, threads):
    """Never send pairing credentials, shell commands or an incoming executable to this process."""
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUTF8="1",
    )
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = str(threads)
    if backend == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_num_threads(threads)
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, budget / torch.cuda.get_device_properties(0).total_memory)
        )
    if backend == "mlx":
        import mlx.core as mx

        if hasattr(mx, "set_memory_limit"):
            mx.set_memory_limit(budget)
    if job["kind"] == "trial":
        model, inputs = _staged_model(model, inputs, job["spec"], work)
        metrics = _replay(job, inputs, work, model, backend, budget)
    else:
        from .native_compute import compute

        outputs, metrics = compute(job["kind"], job["spec"], inputs, backend)
        for name, data in outputs.items():
            if name not in ("dx", "da", "db"):
                raise ValueError("Unexpected compute output")
            (work / name).write_bytes(data)
    (work / "metrics.json").write_bytes(_json(metrics))


def _tensor_loop(pipe, backend, threads):
    """Only private parent-generated paths and preflighted numeric requests cross this pipe."""
    try:
        while True:
            try:
                request = pipe.recv()
            except EOFError:
                return
            if request is None:
                return
            work, job, inputs, budget = request
            if job["kind"] not in ("head", "lora"):
                raise ValueError("Use a fresh process for model trials")
            _run_child(work, job, inputs, None, backend, budget, threads)
            pipe.send_bytes(b"ok")
            del request, job, inputs
    finally:
        pipe.close()


class TensorSession:
    """Keep only the trusted tensor runtime warm between adjacent requests."""

    def __init__(self):
        self.child = None
        self.pipe = None
        self.last = 0.0

    def close(self):
        child = self.child
        if child is None:
            return
        self.child = None
        self.pipe.close()
        child.join(0.5)
        if child.is_alive():
            child.terminate()
            child.join(2)
        if child.is_alive():
            child.kill()
            child.join()
        child.close()

    def run(self, work, job, inputs, args, budget, check):
        try:
            if self.child is not None and not self.child.is_alive():
                self.close()
            if self.child is None:
                ctx = multiprocessing.get_context("spawn")
                self.pipe, other = ctx.Pipe()
                child = ctx.Process(
                    target=_tensor_loop, args=(other, args.backend, args.threads), daemon=True
                )
                child.start()
                other.close()
                self.child = child
            proc = psutil.Process(self.child.pid)
            self.pipe.send((work, job, inputs, budget))
            while True:
                check()
                if proc.memory_info().rss > budget:
                    raise MemoryError("Tensor process exceeded its RAM allowance")
                if self.pipe.poll(0.1):
                    if self.pipe.recv_bytes(8) != b"ok":
                        raise RuntimeError("Invalid tensor worker completion")
                    break
                if not self.child.is_alive():
                    raise RuntimeError("Tensor process exited")
            self.last = time.monotonic()
            return json.loads(_read(work / "metrics.json"))
        except BaseException:
            self.close()
            raise


def _execute(work, job, inputs, model, args, budget, check):
    session = getattr(args, "tensor_session", None)
    if session:
        if job["kind"] in ("head", "lora"):
            return session.run(work, job, inputs, args, budget, check)
        session.close()
    child = multiprocessing.get_context("spawn").Process(
        target=_run_child,
        args=(work, job, inputs, model, args.backend, budget, args.threads),
        daemon=True,
    )
    child.start()
    try:
        proc = psutil.Process(child.pid)
        while child.is_alive():
            check()
            try:
                if proc.memory_info().rss > budget:
                    raise MemoryError("Worker process exceeded its RAM allowance")
                if shutil.disk_usage(work).free < 128 * MIB:
                    raise RuntimeError("Worker low on disk")
            except psutil.NoSuchProcess:
                break
            child.join(0.25)
        child.join()
        if child.exitcode:
            raise RuntimeError("Compute failed. Inspect the local worker log.")
        return json.loads(_read(work / "metrics.json"))
    finally:
        if child.is_alive():
            child.terminate()
            child.join(3)
            if child.is_alive():
                child.kill()
                child.join()
        child.close()


def _preflight(job, args, budget):
    _name(job["model"])
    _number(job["memory_bytes"], 1, budget)
    inputs = job["inputs"]
    if not isinstance(inputs, dict) or not 1 <= len(inputs) <= 512:
        raise ValueError("Invalid input count")
    if job["kind"] == "trial":
        if args.backend == "cpu" or job["model"] not in args.models:
            raise ValueError("Model alias not enabled for this worker")
        spec = job["spec"]
        _trial_spec(spec)
        if spec["steps"] > args.max_steps or spec["max_seq_len"] > args.max_seq:
            raise ValueError("Trial exceeds local limits")
        evaluating = "candidate" in inputs
        if ("train" in inputs) == evaluating or not {"manifest", "val"} <= inputs.keys():
            raise ValueError("Missing trial input")
        for k, v in inputs.items():
            if k == "candidate":
                _number(v["size"], 1, MAX_ADAPTER)
            elif k in ("manifest", "train", "val"):
                _number(v["size"], 1, MAX_CONTROL if k == "manifest" else 4 * MIB)
            elif re.fullmatch("r[0-9]{1,3}", k):
                _number(v["size"], 1, 512 * MIB)
            elif re.fullmatch("w[0-9]{1,3}", k) and job["model"] in args.receive_model:
                _number(v["size"], 1, 16 * GIB)
            else:
                raise ValueError("Unexpected trial input or weight transfer disabled")
        return (
            {"report": MAX_CONTROL}
            if evaluating
            else {"adapter": MAX_ADAPTER, "report": MAX_CONTROL}
        )
    from .native_compute import io_sizes, memory_bytes

    required, outputs = io_sizes(job["kind"], job["spec"])
    if (
        {k: v["size"] for k, v in inputs.items()} != required
        or memory_bytes(job["kind"], job["spec"]) > budget
        or max(outputs.values()) > MAX_ADAPTER
    ):
        raise ValueError("Invalid tensor layout or insufficient local memory")
    return outputs


@contextlib.contextmanager
def _heartbeat(client, lease, seconds, max_seconds):
    lost = threading.Event()
    stop = threading.Event()
    end = time.monotonic() + max_seconds

    def pulse():
        while not stop.wait(min(30, seconds / 3)):
            try:
                client.post("heartbeat", lease)
            except Exception:
                lost.set()
                return

    def check():
        if lost.is_set():
            raise LeaseLost("Heartbeat interrupted")
        if time.monotonic() > end:
            raise TimeoutError("Local job deadline reached")

    thread = threading.Thread(target=pulse, daemon=True)
    thread.start()
    try:
        yield check
    finally:
        stop.set()
        thread.join(1)


def _process(client, store, job, args, budget):
    lease = dict(id=_name(job["id"]), lease=_name(job["lease"]))
    prefix = lease["id"] + "/" + lease["lease"]
    try:
        outputs = _preflight(job, args, budget)
        with _heartbeat(
            client, lease, _number(job["lease_seconds"], 5, 86400), args.max_seconds
        ) as check:
            store.reserve(job["inputs"])
            inputs = {k: store.fetch(client, prefix, v, check) for k, v in job["inputs"].items()}
            check()
            with tempfile.TemporaryDirectory(dir=store.root.parent, prefix="scratch-") as scratch:
                work = Path(scratch)
                metrics = _execute(
                    work, job, inputs, args.models.get(job["model"]), args, budget, check
                )
                for name, limit in outputs.items():
                    check()
                    path = work / name
                    size = path.stat().st_size
                    if (
                        path.is_symlink()
                        or not 0 < size <= limit
                        or (job["kind"] != "trial" and size != limit)
                    ):
                        raise ValueError("Unexpected worker output size")
                    client.upload(prefix, name, path)
                check()
                client.post("finish", dict(lease, metrics=metrics))
                print("Completed", lease["id"], flush=True)
    except LeaseLost:
        print("Lease lost, discarded results", lease["id"], flush=True)
    except (ConnectionError, http.client.HTTPException, ssl.SSLError):
        # The broker can reassign an interrupted lease. Keep partial downloads for Range retries.
        raise
    except Exception as exc:
        # No remote exception traces, local checkpoint paths or raw training records.
        print(
            "Failed", lease["id"], type(exc).__name__, str(exc)[:240], file=sys.stderr, flush=True
        )
        client.post(
            "finish", dict(lease, error=f"Desktop {type(exc).__name__}. Check worker logs.")
        )


def _capacity(args, store, client):
    from .hardware import read_cgroup_memory_limit_bytes

    avail = psutil.virtual_memory().available
    memory = min(avail, int(args.memory_gb * GIB))
    cgroup = read_cgroup_memory_limit_bytes()
    if cgroup:
        current = Path("/sys/fs/cgroup/memory.current")
        used = int(current.read_text()) if current.is_file() else 0
        memory = min(memory, max(0, cgroup - used))
    if args.backend == "cuda":
        import torch

        memory = min(memory, torch.cuda.mem_get_info(0)[0])
    return dict(
        version=1,
        wait_ms=0 if args.once else 10000,
        name=client.name,
        backend=args.backend,
        platform={"Darwin": "macos"}.get(platform.system(), platform.system().lower()),
        models=list(args.models),
        receive_models=list(args.receive_model),
        max_steps=args.max_steps,
        max_seq=args.max_seq,
        cache_bytes=store.quota,
        kinds=["head", "lora"] + (["trial"] if args.models else []),
        memory_bytes=memory,
        disk_bytes=min(store.quota, max(0, shutil.disk_usage(store.root).free - 128 * MIB)),
        cached=store.cached(),
        rate=args.rate,
        mbps=args.mbps,
        rtt_ms=args.rtt_ms,
    )


def _worker(root, args, stop, paused):
    pair = _pairing(_protect(_private(root / "pairing"), True))
    client = Client(pair, args.ca)
    args.tensor_session = TensorSession() if args.keep_tensors and not args.once else None
    key = hashlib.sha256(_json(pair)).hexdigest()[:24]
    store = Store(root / key / "blobs", int(args.disk_gb * GIB))
    lock = store.root.parent / "worker.pid"
    if lock.exists():
        pid = int(_read(lock, 32))
        if psutil.pid_exists(pid):
            raise RuntimeError("A worker for this pairing is already active")
        lock.unlink()
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        print(f"Connected as {client.name} · {args.backend} · press Ctrl+C to stop", flush=True)
        for tmp in store.root.parent.glob("scratch-*"):
            if tmp.is_dir() and not tmp.is_symlink():
                shutil.rmtree(tmp)
        while not stop.is_set():
            session = args.tensor_session
            if session and (paused.is_set() or time.monotonic() - session.last > args.keep_tensors):
                session.close()
            if paused.is_set():
                stop.wait(1)
                continue
            try:
                caps = _capacity(args, store, client)
                reply = client.post("claim", caps)
                job = reply["job"]
                if job:
                    _process(client, store, job, args, caps["memory_bytes"])
                if args.once:
                    return
                if not job:
                    stop.wait(_number(reply.get("retry", 3), 1, 300, integer=False))
            except (OSError, http.client.HTTPException, LeaseLost) as exc:
                if args.once:
                    raise
                print(
                    "Broker unavailable, retrying", type(exc).__name__, file=sys.stderr, flush=True
                )
                stop.wait(5)
    finally:
        if args.tensor_session:
            args.tensor_session.close()
        lock.unlink(missing_ok=True)


def _desktop(root, args):
    stop = threading.Event()
    paused = threading.Event()
    if not args.tray:
        return _worker(root, args, stop, paused)
    import pystray
    from PIL import Image, ImageDraw

    picture = Image.new("RGB", (64, 64), "#142338")
    for i in (12, 28, 44):
        ImageDraw.Draw(picture).rounded_rectangle((10, i, 54, i + 8), 4, fill="#6de0b5")

    def pause(icon, item):
        paused.set() if not paused.is_set() else paused.clear()
        icon.update_menu()

    icon = pystray.Icon(
        "LayerStream",
        picture,
        "LayerStream · " + args.backend,
        pystray.Menu(
            pystray.MenuItem(
                lambda item: "Resume" if paused.is_set() else "Pause after job", pause
            ),
            pystray.MenuItem("Quit after job", lambda icon, item: stop.set()),
        ),
    )

    def run(icon):
        icon.visible = True
        try:
            _worker(root, args, stop, paused)
        finally:
            icon.stop()

    icon.run(setup=run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path.home() / ".layerstream" / "desktop")
    sub = parser.add_subparsers(dest="action", required=True)
    pair = sub.add_parser("pair")
    pair.add_argument("--name")
    pair.add_argument("--url")
    pair.add_argument("--pair-file", type=Path)
    run = sub.add_parser("run")
    run.add_argument("--backend", choices=["mlx", "cuda", "cpu", "auto"], default="auto")
    run.add_argument("--memory-gb", default=4.0, type=float)
    run.add_argument(
        "--disk-gb", default=8.0, type=float, help="Persistent input cache capacity in GiB"
    )
    run.add_argument("--threads", default=2, type=int)
    run.add_argument("--max-steps", default=MAX_STEPS, type=int)
    run.add_argument("--max-seq", default=MAX_SEQUENCE, type=int)
    run.add_argument("--max-seconds", default=3600, type=int)
    run.add_argument("--model", action="append", default=[], metavar="ALIAS=LOCAL_PATH")
    run.add_argument("--receive-model", action="append", default=[], metavar="ALIAS")
    run.add_argument("--ca", type=Path)
    run.add_argument("--rate", type=float, default=1)
    run.add_argument("--mbps", type=float, default=100)
    run.add_argument("--rtt-ms", type=float, default=20)
    run.add_argument(
        "--keep-tensors",
        type=int,
        default=60,
        help="Idle seconds before unloading the tensor runtime, 0 for per-job processes",
    )
    run.add_argument("--once", action="store_true")
    run.add_argument("--tray", action="store_true")
    args = parser.parse_args(argv)
    if os.name != "nt":
        os.umask(0o077)
    root = args.home.expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt" and (root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077):
        parser.error("Use a private worker directory (chmod 700)")
    if args.action == "pair":
        return _pair(root, args)
    _number(args.memory_gb, 0.125, 65536, False)
    _number(args.disk_gb, 0.125, 65536, False)
    _number(args.threads, 1, 1024)
    _number(args.keep_tensors, 0, 86400)
    _number(args.max_steps, 1, MAX_STEPS)
    _number(args.max_seq, 2, MAX_SEQUENCE)
    _number(args.max_seconds, 1, 7 * 86400)
    _number(args.rate, 0.0001, 10000, False)
    _number(args.mbps, 0.001, 1e7, False)
    _number(args.rtt_ms, 0, 60000, False)
    if args.backend == "auto":
        if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
            args.backend = "mlx"
        else:
            try:
                import torch

                args.backend = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                args.backend = "cpu"
    args.models = {}
    for item in args.model:
        alias, sep, directory = item.partition("=")
        path = Path(directory).expanduser().resolve()
        if (
            not sep
            or not directory
            or not (path / "config.json").is_file()
            or alias in args.models
            or args.backend == "cpu"
        ):
            parser.error("Provide a unique local model alias on a CUDA or MLX worker")
        args.models[_name(alias)] = path
    if not set(args.receive_model) <= args.models.keys():
        parser.error("--receive-model requires a matching --model ALIAS=LOCAL_PATH")
    _desktop(root, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        pass
