"""Train the five LoRA-free Qwen4 v2.2 Sushi bridges using bounded layer VJPs."""

from __future__ import annotations

import json
import math
import random
import time

from .config import RunConfig
from .data import PreparedDataset, SimpleTokenizerAdapter, _read_raw_records, tokenize_records
from .deepseek_answers import model_stamp
from .deepseek_eval import sha
from .loss import mlx_chunked_ce_loss
from .quant_cache import PackedBoundaryCache

MIXERS = (15, 19, 23, 27)


def bridge_keys(index, slot):
    if index == 12:
        return [
            "workspace_entry." + k
            for k in ("entry_a_t", "entry_b_t", "norm_s.weight", "norm_a.weight")
        ] + [f"pass.{slot}.workspace_entry." + k for k in ("gs_tanh", "gm")]
    base = f"mixer.{index}."
    return [base + k for k in ("mix_a_t", "mix_b_t", "norm.weight")] + [
        f"pass.{slot}." + base + k for k in ("one_plus_dkappa", "gamma")
    ]


def bridge(current, previous, *weights):
    """Sushi v4 pre-visit semantics. The export stores already transformed gates."""
    import mlx.core as mx

    def streams(x):
        return x.astype(mx.float32).reshape(*x.shape[:-1], *weights[-1].shape)

    def rms(x):
        return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)

    def norm(x, w):
        return x / rms(x) * (1 + w)

    def flat(x):
        return x.reshape(current.shape)

    base, prev = streams(current), streams(previous)
    a, b, *norms, gain, gate = weights
    source = norm(prev, norms[0])
    if len(norms) == 2:
        inputs = mx.concatenate([flat(source), flat(norm(base, norms[1]))], axis=-1)
        residual = base + gain * (source * (rms(base) / rms(source)) - base)
    else:
        inputs = flat(source)
        residual = base * gain
    mid = inputs.astype(mx.bfloat16) @ a.astype(mx.bfloat16)
    delta = streams(mid.astype(mx.float32) @ b.astype(mx.bfloat16).astype(mx.float32))
    return flat(residual + gate * delta * (rms(base) / rms(delta))).astype(current.dtype)


def pass_loss(blocks, anchor, first, params, depth, loss_fn, *, train):
    """Checkpoint layer inputs. Carry cotangents through every previous-core-exit branch."""
    import mlx.core as mx

    state = first
    trace = []
    for slot in range(1, depth):
        previous = state
        state = anchor
        tape = []
        for index in range(12, 28):
            keys = bridge_keys(index, slot) if index == 12 or index in MIXERS else []
            pre = state
            if keys:
                state = bridge(state, previous, *(params[k] for k in keys))
            if train:
                tape.append((index, pre, state, keys))
            state = blocks[index](state)
            mx.eval(state)
        if train:
            trace.append((previous, tape))
    coda = []
    for index in range(28, 40):
        if train:
            coda.append((index, state))
        state = blocks[index](state)
        mx.eval(state)
    if not train:
        return float(loss_fn(state).item()), {}
    loss, grad = mx.value_and_grad(loss_fn)(state)
    mx.eval(loss, grad)

    def back(index, x, g):
        _, (out,) = mx.vjp(blocks[index], [x], [g])
        mx.eval(out)
        return out

    for i, x in reversed(coda):
        grad = back(i, x, grad)
    grads = {}
    for previous, tape in reversed(trace):
        carry = None
        for i, pre, x, keys in reversed(tape):
            grad = back(i, x, grad)
            if keys:
                _, (grad, dprev, *dw) = mx.vjp(
                    bridge, [pre, previous, *(params[k] for k in keys)], [grad]
                )
                carry = dprev if carry is None else carry + dprev
                for name, g in zip(keys, dw, strict=True):
                    grads[name] = grads[name] + g if name in grads else g
                mx.eval(grad, carry, grads)
        grad = carry
    return float(loss.item()), grads


def fit(args, log):
    import mlx.core as mx
    import mlx.optimizers as optim

    from .backends.mlx_backend import MLXStreamingBackend

    stem = "loop_adapter_mlx"
    meta = json.loads((args.adapter / (stem + ".json")).read_text())
    source = args.adapter / (stem + ".safetensors")
    if not (
        meta["sha256"] == sha(source)
        and meta["mixer_layers"] == list(MIXERS)
        and (meta["core_start"], meta["core_end"]) == (12, 28)
        and meta["mixer_source"] == "core_exit"
        and meta["s_hat_mode"] == "rms_match"
        and meta["delta_rms_match"]
        and meta["sushi_compat"]
        and meta["gate_lora_rank"] == meta["coda_lora_layers"] == 0
        and meta["num_passes"] == 3
    ):
        raise ValueError("Expected the verified Qwen4 v2.2 zero-LoRA Sushi export")
    b = MLXStreamingBackend(str(args.model), target_memory_gb=56)
    tok = SimpleTokenizerAdapter.load(b.streamer.model_dir, b.spec.vocab_size)

    train_sources = set()

    def encode(path, prefix):
        records = []
        for raw in _read_raw_records(path):
            if raw.get("split") and raw["split"] != prefix:
                raise ValueError(f"Row reserved for another split in {prefix} data")
            sources = {
                str(raw[k]).strip() for k in ("source_id", "group_id", "document_id") if raw.get(k)
            }
            if prefix == "train":
                train_sources.update(sources)
            elif train_sources & sources:
                raise ValueError("Overlapping Qwen training and validation sources")
            if "messages" in raw:
                records.append(raw)
            elif set(raw).issuperset({"prompt", "completion"}) and not any(
                k in raw for k in ("system", "reasoning", "reasoning_content")
            ):
                records.append(
                    dict(
                        source_id=raw.get("source_id"),
                        messages=[
                            dict(role="user", content=raw["prompt"]),
                            dict(role="assistant", content=raw["completion"]),
                        ],
                    )
                )
            else:
                raise ValueError("Use chat messages or prompt/completion rows for Qwen bridges")
        return tokenize_records(tok, "looped_sft", args.max_tokens, records, prefix)

    train, dropped = encode(args.data, "train")
    val, more = encode(args.validation, "val")
    ds = PreparedDataset(train, val, dropped + more, "looped_sft")
    for key in ("group_id", "prompt_text", "cache_key"):
        if {getattr(x, key) for x in train} & {getattr(x, key) for x in val}:
            raise ValueError("Overlapping Qwen training and validation data")
    if not ds.train or not ds.val or ds.dropped_overlong:
        raise ValueError("Check split sizes and --max-tokens")
    cfg = RunConfig(
        model=str(args.model),
        data=str(args.data),
        output_dir=str(args.out),
        backend="mlx",
        quant_mode="stq_4",
        objective="looped_sft",
        loop_core_span="12-27",
        lora_rank=0,
        stq_resident_gb=args.resident_gb,
        boundary_layer=12,
    )
    cfg.validate()
    stamp = model_stamp(args.model)
    binding = dict(
        source=stamp,
        backend_family="hf-causal-lm",
        boundary_layer=12,
        hidden_size=b.spec.hidden_size,
        model_sha256=b.streamer.identity_sha256(12),
    )
    cache = PackedBoundaryCache(
        args.cache / ("q12-" + stamp),
        binding,
        cache_dtype="bf16",
        disk_quota_gb=2,
    )
    examples = ds.train + ds.val
    stats = b.precache_prefix(examples, cache, 12)
    log("cache", stats=stats)
    info = b.setup_suffix(12, cfg)
    b.container.eval()
    log("loaded", info=info)
    original = mx.load(str(source))
    expected = {k for slot in (1, 2) for i in (12, *MIXERS) for k in bridge_keys(i, slot)}
    if set(original) != expected:
        raise ValueError("Unexpected Qwen bridge keys")
    params = {k: v.astype(mx.float32) for k, v in original.items()}
    blocks = {
        i: (lambda x, layer=blk: b._run_block(layer, x, None, use_ckpt=False))
        for i, blk in enumerate(b.container.blocks, 12)
    }
    # Boundary 12 is before the first mixer. No learned weight affects the first core exit.
    exits = PackedBoundaryCache(
        args.cache / ("q28-" + stamp),
        {
            **binding,
            "boundary_layer": 28,
            "model_sha256": b.streamer.identity_sha256(28),
            "path": "frozen-qwen-v22-1",
        },
        cache_dtype="bf16",
        disk_quota_gb=2,
    )
    fixed = {}

    def compute(ex, d, train):
        import numpy as np

        from .backends.mlx_backend import _u16_to_mlx_bf16

        def checked(store):
            raw = store.get_bf16_u16(ex.cache_key, verify_checksum=True)
            return _u16_to_mlx_bf16(mx, raw[None])

        h = checked(cache)
        key = ex.cache_key
        if key not in fixed:
            hit = exits.has(key)
            if hit:
                first = checked(exits)
            else:
                _, first = b._loop_start(h, None, use_ckpt=False)
                mx.eval(first)
                if first.dtype == mx.bfloat16:
                    exits.put(key, np.asarray(first[0].astype(mx.float32)), flush=True)
                    if not mx.array_equal(first, checked(exits)).item():
                        raise ValueError("First pass cache changed hidden state")
            log("first_pass", cached=hit, key=key, peak_gib=b.peak_memory_gb())
            if sum(z.nbytes for z in fixed.values()) + first.nbytes <= 512 * 2**20:
                fixed[key] = first
        else:
            first = fixed[key]

        def objective(state):
            return mlx_chunked_ce_loss(
                b.container.norm(state), ex.labels, b.container.head, chunk_tokens=32
            )[0]

        result = pass_loss(blocks, h, first, params, d, objective, train=train)
        b._check_memory_limit("Qwen bridge fit")
        return result

    depths = sorted({1, 2, args.depth})

    def validate(step):
        start = time.monotonic()
        vals = {d: sum(compute(ex, d, False)[0] for ex in ds.val) / len(ds.val) for d in depths}
        log(
            "validation",
            step=step,
            nll_by_T=vals,
            seconds=time.monotonic() - start,
            peak_gib=b.peak_memory_gb(),
        )

    validate(0)
    rng = random.Random(args.seed)
    pool = []
    optimizers = [
        optim.AdamW(args.lr, weight_decay=0.01),
        optim.AdamW(args.lr * args.gate_mult, weight_decay=0),
    ]
    for i in range(args.steps):
        if not pool:
            pool = list(ds.train)
            rng.shuffle(pool)
        start = time.monotonic()
        loss, grads = compute(pool.pop(), args.depth, True)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        if not math.isfinite(float(norm.item())) or not math.isfinite(loss):
            raise ValueError("Non-finite training result")
        for group, opt in enumerate(optimizers):
            grad = {k: v for k, v in grads.items() if k.startswith("pass.") == bool(group)}
            new = opt.apply_gradients(grad, {k: params[k] for k in grad})
            params.update(new)
            mx.eval(params, opt.state)
        log(
            "update",
            step=i + 1,
            depth=args.depth,
            loss=loss,
            grad_norm=float(norm.item()),
            seconds=time.monotonic() - start,
            peak_gib=b.peak_memory_gb(),
        )
    dest = args.out / "adapter"
    dest.mkdir()
    output = dest / source.name
    packed = {k: a.astype(original[k].dtype) for k, a in params.items()}
    mx.save_safetensors(str(output), packed)
    params = {k: v.astype(mx.float32) for k, v in packed.items()}
    (dest / (stem + ".json")).write_text(
        json.dumps(dict(meta, sha256=sha(output), source_ckpt="layerstream"), indent=2)
    )
    log("export", sha=sha(output))
    validate(args.steps)
