"""Research sweep of selective Qwen4 expert expansion. See docs/qwen4-expert-sweep.md."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from layerstream.backends.mlx_backend import MLXStreamingBackend
from layerstream.config import RunConfig
from layerstream.data import SimpleTokenizerAdapter, tokenize_records
from layerstream.generation import digest, model_identity, prompt_ids
from layerstream.models.qwen4_replay import TailPolicy, state_for
from layerstream.qwen_pack import check_bf16
from layerstream.trainer import _cache_access

K = 20
now = time.monotonic


def log(**d):
    print(json.dumps(d), flush=True)


def dump(path, d):
    with path.open("x") as f:
        json.dump(d, f, indent=2)


def read(path):
    return json.loads(path.read_text())


def check_phase(root, phase):
    if (root / "test-results.json").exists():
        raise ValueError("Holdout retired. Start a new study with fresh data.")
    locked = (root / "locked.json").exists()
    if phase == "test" and not locked:
        raise ValueError("Confirm and lock the selection before opening test data")
    if phase != "test" and locked:
        raise ValueError("Final selection already locked")


def bind_study(root, model):
    """Prevent old metrics or weights from silently surviving changes to the grid or data."""
    binding = root / "study-binding.json"
    expected = dict(
        model=model,
        boundary=K,
        recipe=sha(Path(__file__)),
        data={s: sha(root / f"{s}.jsonl") for s in ("train", "dev", "confirm", "test")},
    )
    if binding.exists():
        if read(binding) != expected:
            raise ValueError("Study inputs changed. Use a fresh directory.")
    elif any(
        (root / name).exists()
        for name in (
            "states",
            "screen",
            "fixed-individual",
            "individual",
            "audit",
            "confirmation",
            "locked.json",
        )
    ):
        raise ValueError("Unbound study artifacts. Use a fresh directory.")
    else:
        dump(binding, expected)


def init(a):
    check_bf16(a.model)
    b = DecisionBackend(str(a.model), target_memory_gb=40, evict_page_cache=False)
    if b.spec.num_layers != 40 or not b._layer_kw_qwen4:
        raise ValueError("Qwen4 required")
    cfg = RunConfig(
        model=str(a.model),
        data=str(a.root / "train.jsonl"),
        output_dir=str(a.root),
        backend="mlx",
        quant_mode="mlx_affine4",
        boundary_layer=K,
        grad_checkpoint=False,
        seed=83490,
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0,
        weight_decay=0,
    )
    tok = SimpleTokenizerAdapter.load(a.model)
    data = {}
    seen = set()
    groups = set()
    for split in ("train", "dev", "confirm", "test"):
        if split == "test" and a.phase != "test":
            continue
        raw = list(map(json.loads, (a.root / (split + ".jsonl")).read_text().splitlines()))
        rows, dropped = tokenize_records(tok, "sft", 256, raw, split)
        if dropped or not rows:
            raise ValueError("Bad row count")
        ids = [prompt_ids(r, tok) for r in rows]
        for row, p in zip(rows, ids, strict=True):
            if (
                len(p) < 4
                or row.supervised_tokens != 2
                or row.response_text not in list("ABCDEFGH")
            ):
                raise ValueError("Single letter tasks only")
            if tuple(p) in seen or row.group_id in groups:
                raise ValueError("Duplicate prompt or source")
            seen.add(tuple(p))
            groups.add(row.group_id)
        data[split] = (ids, [row.input_ids[-2] for row in rows])
    return b, cfg, tok, data


def cache_dir(a, b, cfg, ids):
    return a.root / "states" / digest("q4-decision-v1", model_identity(b, cfg), K, ids)


def prepare(a, b, cfg, ids):
    """Cache stock state before the prompt's final token at each intervention layer."""
    root = cache_dir(a, b, cfg, ids)
    ready = root / "ready.json"
    if ready.exists():
        log(reused=len(ids), path=str(root))
        return root
    root.mkdir(exist_ok=True, parents=True)
    t = now()
    emb = b._load_embedding_only()
    xs = [mx.array([p], dtype=mx.int32) for p in ids]
    h = [mx.tile(emb(x), (1, 1, b._hc_count)) for x in xs]
    mx.eval(h)
    del emb
    lengths = [len(p) - 1 for p in ids]
    pad = max(lengths)
    for i in range(40):
        layer = b._load_single_layer(i)
        layer.eval()
        if layer.mlp.top_k != 8 or not layer.mlp.norm_topk_prob:
            raise ValueError("Expected normalized top eight")
        if i == K:
            mx.save_safetensors(
                str(root / "boundary.safetensors"), {str(j): v for j, v in enumerate(h)}
            )
            first = [v[:, -1:] for v in h]
            mx.save_safetensors(
                str(root / "start.safetensors"),
                dict(h=mx.concatenate(first), lengths=mx.array(lengths)),
            )
            h = [v[:, :-1] for v in h]
        keys = []
        values = []
        references = []
        for j, x in enumerate(xs):
            state = b._generation_cache(layer) if i >= K else None
            y = b._call_decoder_layer(layer, h[j], input_ids=x if i < K else x[:, :-1], cache=state)
            mx.eval(y)
            h[j] = y
            if i < K:
                continue
            if layer.is_linear:
                k, v = state[0], state[1]
            else:
                n = lengths[j]
                if state.offset != n or n + 1 > 2048:
                    raise ValueError("Unsupported attention state")

                def padded(z):
                    return mx.pad(z[:, :, :n], [(0, 0), (0, 0), (0, pad - n), (0, 0)])

                k, v = padded(state.kv.keys), padded(state.kv.values)
            mx.eval(k, v)
            keys.append(k)
            values.append(v)
            if j < 8:
                first[j] = b._call_decoder_layer(layer, first[j], input_ids=x[:, -1:], cache=state)
                mx.eval(first[j])
                references.append(first[j])
        if i >= K:
            tensors = dict(
                k=mx.concatenate(keys),
                v=mx.concatenate(values),
                reference=mx.concatenate(references),
            )
            mx.save_safetensors(str(root / f"{i}.safetensors"), tensors)
            del tensors
        del layer
        mx.clear_cache()
        b._check_memory_limit("frozen prefill")
        if i % 4 == 3:
            log(layer=i, rows=len(ids), seconds=round(now() - t, 2), peak=b.peak_memory_gb())
    dump(ready, dict(count=len(ids), time=now() - t))
    return root


class Engine:
    def __init__(self, b, cfg, cache):
        cfg.target_modules = ["gate", "q_proj", "k_proj", "v_proj", "o_proj"]
        b.setup_suffix(K, cfg)
        self.b = b
        self.cfg = cfg
        self.blocks = b.suffix_layers
        self.c = b.container
        self.initial = [
            (i, path, mod, mod.lora_a, mod.lora_b) for i, path, mod in b._iter_lora_wrappers()
        ]
        self.read(cache)

    def read(self, cache):
        start = mx.load(str(cache / "start.safetensors"))
        self.h = start["h"]
        self.lengths = start["lengths"]
        self.state = {i: mx.load(str(cache / f"{i}.safetensors")) for i in self.blocks}
        self.cache = cache
        self.stock = {K: self.h}
        if self.lengths.min().item() < 1 or self.lengths.max().item() >= 2048:
            raise ValueError("Length")
        for i in self.blocks:
            state = self.state[i]
            if state["k"].shape[0] != self.h.shape[0] or state["v"].shape[0] != self.h.shape[0]:
                raise ValueError("Invalid cache")
        log(states=len(self.state), rows=self.h.shape[0], memory=self.b.active_memory_gb())

    def configure(self, s):
        self.c.freeze()
        self.c.eval()
        for i, m in self.blocks.items():
            m.mlp.expanded_k = 8
            if "tail_policy" in m.mlp:
                del m.mlp.tail_policy
            if i in s["layers"]:
                m.mlp.expanded_k = s["width"]
                policy = TailPolicy(s["strength"], s["comp"], s["gate"])
                m.mlp.tail_policy = policy
                if s["gate"] in ("expert", "layer"):
                    policy.unfreeze()
        for i, path, mod, a, b in self.initial:
            mod.lora_a, mod.lora_b = a, b
            mod.adapter_enabled = i >= s["start"] and (
                s["site"] == "both"
                or s["site"] == ("router" if path == "mlp.gate" else "attention")
            )
            if mod.adapter_enabled:
                mod.unfreeze(recurse=False, keys=["lora_a", "lora_b"], strict=True)
        self.start = min([s["start"], *s["layers"]])
        self.spec = s

    def params(self):
        return dict(tree_flatten(self.c.trainable_parameters()))

    def restore(self, d):
        p = self.params()
        if p.keys() != d.keys() or any(p[k].shape != v.shape for k, v in d.items()):
            raise ValueError("Parameter mismatch")
        self.c.load_weights(list(d.items()), strict=False)

    def hidden(self, rows, checking=False):
        start = self.start
        h = self.stock[start][rows]
        for i in range(start, 40):
            layer = self.blocks[i]
            cache = state_for(layer, self.state[i], self.lengths, rows)
            h = self.b._call_decoder_layer(layer, h, None, cache=cache)
            if checking:
                mx.eval(h)
                self.stock[i + 1] = h
        return h

    def logits(self, h):
        return self.c.head(self.c.norm(h)[:, -1, :]).astype(mx.float32)

    def predict(self, rows):
        self.c.eval()
        logits = self.logits(self.hidden(rows))
        if not mx.all(mx.isfinite(logits)).item():
            raise ValueError("nonfinite logits")
        return mx.argmax(logits, axis=-1).tolist()

    def check(self):
        self.configure(setting(start=K))
        t = now()
        self.hidden(slice(None), True)
        diffs = {}
        for i in self.blocks:
            ref = self.state[i]["reference"].astype(mx.float32)
            err = mx.linalg.norm(self.stock[i + 1][:8].astype(mx.float32) - ref) / mx.linalg.norm(
                ref
            )
            diffs[i] = round(err.item(), 5)
        ref = mx.argmax(self.logits(self.state[39]["reference"]), axis=-1).tolist()
        got = mx.argmax(self.logits(self.stock[40][:8]), axis=-1).tolist()
        log(
            check_s=round(now() - t, 2),
            relative_error=diffs,
            match=sum(x == y for x, y in zip(ref, got)),
            memory=self.b.active_memory_gb(),
        )
        if max(diffs.values()) > 0.1 or got != ref:
            raise ValueError("Check batched replay against individual decode")

    def train(self, labels, steps, lr, seed):
        mx.random.seed(seed)
        opt = optim.Adam(learning_rate=lr)
        size = 16
        order = list(range(len(labels)))
        rng = random.Random(seed)
        if len(order) % size:
            raise ValueError("Expected whole batches")
        initial = self.params()
        if not initial or not all(k.endswith(("lora_a", "lora_b", "delta")) for k in initial):
            raise ValueError("Unexpected trainables")
        self.c.train()

        def loss(model, rows, expected):
            logits = self.logits(self.hidden(rows))
            return nn.losses.cross_entropy(logits, expected, reduction="mean")

        vg = nn.value_and_grad(self.c, loss)
        trace = []
        for step in range(steps):
            offset = (step * size) % len(order)
            if offset == 0:
                rng.shuffle(order)
            batch = order[offset : offset + size]
            x = mx.array(batch)
            y = mx.array([labels[j] for j in batch])
            opt.learning_rate = lr * (0.55 + 0.45 * math.cos(step * math.pi / steps))
            v, g = vg(self.c, x, y)
            if (
                not math.isfinite(v.item())
                or not mx.all(mx.stack([mx.all(mx.isfinite(z)) for _, z in tree_flatten(g)])).item()
            ):
                log(
                    step=step,
                    loss=v.item(),
                    bad=[k for k, z in tree_flatten(g) if not mx.all(mx.isfinite(z)).item()],
                )
                raise ValueError("bad gradients")
            g, n = optim.clip_grad_norm(g, 1.0)
            opt.update(self.c, g)
            mx.eval(v, n, self.c.trainable_parameters(), opt.state)
            if not math.isfinite(v.item() + n.item()):
                raise ValueError("nonfinite learning signal")
            trace.append(round(v.item(), 5))
        if not any((v != initial[k]).any().item() for k, v in self.params().items()):
            raise ValueError("Parameters did not change")
        return trace


def setting(layers=(), width=8, strength=1.0, comp=0.0, gate="fixed", site="none", start=40):
    return dict(
        layers=list(layers),
        width=width,
        strength=strength,
        comp=comp,
        gate=gate,
        site=site,
        start=start,
    )


def assess(pred, labels):
    ok = [int(x == y) for x, y in zip(pred, labels, strict=True)]
    return dict(score=sum(ok), correct=ok, tokens=pred)


def sweep(a, b, cfg, tok, data, cache):
    eng = Engine(b, cfg, cache)
    eng.check()
    if a.phase == "rescore":
        return rescore(a, eng, data)
    if a.phase == "audit":
        return audit(a, eng, data)
    if a.phase == "test":
        return test_locked(a, eng, data, tok)
    run(a, eng, data, tok)


def run(a, e, data, tok):
    start = len(data["train"][0])
    dev = data["dev"][1]
    rows = slice(start, start + len(dev))
    if a.phase == "probe":
        for s in (
            setting(start=36, site="attention"),
            setting([31, 35, 39], 12, 0.25, 0.5, "expert", "both", 36),
        ):
            e.configure(s)
            before = e.predict(rows)
            t = now()
            loss = e.train(data["train"][1], 3, 0.00025, 83490)
            after = e.predict(rows)
            log(
                probe=s,
                steps=3,
                secs=now() - t,
                loss=loss,
                before=assess(before, dev)["score"],
                after=assess(after, dev)["score"],
            )
    else:
        experiment(a, e, data, tok)


def patterns():
    groups = [list(range(i, i + 4)) for i in range(K, 40, 4)]
    groups += [list(range(i, 40)) for i in (K, 28, 32, 36)]
    groups += [list(range(K + j, 40, 4)) for j in range(4)]
    return groups


def specifications():
    yield setting()
    for i in range(K, 40):
        for w in (10, 12, 16):
            yield setting([i], w)
    for group in patterns():
        for w in (10, 12, 16):
            for scale, comp, gate in [
                (1.0, 0.0, "fixed"),
                (0.25, 0.0, "fixed"),
                (1.0, 1.0, "fixed"),
                (0.6, 0.5, "relative"),
            ]:
                yield setting(group, w, scale, comp, gate)


def experiment(a, e, data, tok):
    if a.phase != "screen":
        return validate(a, e, data, tok)
    rows = slice(len(data["train"][1]), len(data["train"][1]) + len(data["dev"][1]))
    labels = data["dev"][1]
    t = now()

    def write(key, s, **extra):
        result = a.root / "screen" / f"{key}.json"
        if result.exists():
            return read(result)
        e.configure(s)
        start = now()
        trace = []
        if "steps" in extra:
            trace = e.train(data["train"][1], extra["steps"], extra["lr"], 83490)
            mx.save_safetensors(str(result.with_suffix(".safetensors")), e.params())
        trained = now()
        d = assess(e.predict(rows), labels)
        record = dict(
            name=key,
            spec=s,
            train_s=round(trained - start, 3),
            eval_s=round(now() - trained, 3),
            trace=trace,
            **extra,
            **d,
        )
        dump(result, record)
        return record

    (a.root / "screen").mkdir(exist_ok=True)
    fixed = []
    for j, s in enumerate(specifications()):
        r = write(f"fixed-{j:03}", s)
        fixed.append(r)
        if j % 30 == 0:
            log(fixed=j + 1, best=max(x["score"] for x in fixed), seconds=round(now() - t, 1))

    fixed = rank_fixed(a, e, data, fixed)
    recipes = select_policies(fixed)
    policy_path = a.root / "policies.json"
    if not policy_path.exists():
        dump(policy_path, recipes)
    elif read(policy_path) != recipes:
        raise ValueError("Policy selection changed. Use a fresh study.")
    log(best_fixed=recipes[1], policies=len(recipes), elapsed=round(now() - t, 2))
    train_grid(write, recipes, t)


def select_policies(fixed):
    def key(r):
        return (-r["score"], len(r["spec"]["layers"]) * (r["spec"]["width"] - 8), r["name"])

    best = []
    for r in sorted(fixed[1:], key=key):
        s = r["spec"]
        if s["layers"] not in [x["layers"] for x in best] and len(s["layers"]) > 1:
            best.append(s)
            if len(best) == 3:
                break
    good = []
    for r in sorted(fixed[1:61], key=key):
        i = r["spec"]["layers"][0]
        if i not in good:
            good.append(i)
    recipes = [
        setting(),
        *best,
        setting(sorted(good[:5]), 12, 0.5, 0.5, "expert"),
        setting(sorted(good[:8]), 16, 0.25, 0.0, "layer"),
        setting(range(32, 40), 12, 0.5, 1.0, "expert"),
        setting(range(36, 40), 16, 1.0, 0.0, "expert"),
        setting(range(20, 40), 10, 0.25, 0.5, "relative"),
    ]
    # Include partial-mass and learned versions of the best fixed layer schedule.
    recipes.extend(
        [
            dict(best[0], gate="expert", strength=0.5),
            dict(best[0], width=16, gate="layer", strength=0.35),
        ]
    )
    return recipes


def train_grid(write, recipes, t):
    grid = [
        (38, "attention", 0.0006, 16),
        (36, "both", 0.0003, 16),
        (32, "attention", 0.0002, 16),
        (36, "router", 0.0008, 16),
        (36, "attention", 0.0006, 24),
        (32, "both", 0.0004, 8),
        (28, "attention", 0.00025, 8),
        (36, "attention", 0.00015, 16),
    ]
    results = []
    for j, (start, site, lr, steps) in enumerate(grid):
        for i, p in enumerate(recipes):
            r = write(
                f"train-{j}-{i:02}",
                dict(p, start=start, site=site),
                steps=steps,
                lr=lr,
                policy=i,
                training=j,
            )
            results.append(r)
            log(
                trial=r["name"],
                score=r["score"],
                seconds=r["train_s"] + r["eval_s"],
                elapsed=round(now() - t, 1),
            )
    log(done=len(results), elapsed=now() - t)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native(e, rows, *, save=None, reuse=None):
    """Individual final-token decoding in the ordinary cache, without padded batching."""
    from mlx_lm.models.cache import ArraysCache

    e.c.eval()
    last = []
    if save is not None and (reuse is not None or e.start != 40):
        raise ValueError("Only the unmodified model can supply shared states")
    for j in rows:
        h = e.h[j : j + 1]
        n = e.lengths[j].item()
        for i, layer in e.blocks.items():
            if reuse is not None and i < e.start:
                h = reuse[j, i]
                continue
            s = e.state[i]
            c = e.b._generation_cache(layer)
            if isinstance(c, ArraysCache):
                c[0], c[1] = s["k"][j : j + 1], s["v"][j : j + 1]
            else:
                if (n + 1) // layer.self_attn.indexer.ratio > layer.self_attn.indexer.block_topk:
                    raise ValueError("Sparse history")
                c.kv.keys = mx.array(s["k"][j : j + 1, :, :n])
                c.kv.values = mx.array(s["v"][j : j + 1, :, :n])
                c.kv.offset = n
            h = e.b._call_decoder_layer(layer, h, None, cache=c)
            if save is not None:
                save[j, i] = h
        mx.eval(h)
        last.append(h)
    logits = e.logits(mx.concatenate(last))
    if not mx.all(mx.isfinite(logits)).item():
        raise ValueError("Bad scores")
    return mx.argmax(logits, axis=-1).tolist()


def rank_fixed(a, e, data, fixed):
    """Use the same individual decoding rule to choose the policies entering training."""
    root = a.root / "fixed-individual"
    root.mkdir(exist_ok=True)
    labels = data["dev"][1]
    start = len(data["train"][0])
    rows = range(start, start + len(labels))
    t = now()
    states = {}
    e.configure(setting())
    original = native(e, rows, save=states)
    ranked = []
    for i, r in enumerate(fixed):
        dest = root / (r["name"] + ".json")
        if dest.exists():
            d = read(dest)
            if d["spec"] != r["spec"]:
                raise ValueError("Stale fixed policy")
        else:
            e.configure(r["spec"])
            tokens = native(e, rows, reuse=states)
            if (i == 0 and tokens != original) or (i and i % 50 == 0 and tokens != native(e, rows)):
                raise ValueError("Intermediate state reuse changed the result")
            d = dict(spec=r["spec"], **assess(tokens, labels))
            dump(dest, d)
        ranked.append(dict(r, **d))
        if i % 40 == 0 or i == len(fixed) - 1:
            log(individual_fixed=i + 1, seconds=round(now() - t, 2))
    return ranked


def full(e, indices, policies, labels, dest):
    """Recompute all prompt positions wherever the selected routing could have changed."""
    e.configure(setting(start=K))
    snapshots = mx.load(str(e.cache / "boundary.safetensors"))
    starts = {min(s["layers"], default=40) for s in policies}
    states = {}
    h = [snapshots[str(i)] for i in indices]
    for i, layer in e.blocks.items():
        if i in starts:
            states[i] = h
        h = [e.b._call_decoder_layer(layer, x, None) for x in h]
        mx.eval(h)
    states[40] = h
    for j, s in enumerate(policies):
        path = dest / f"full-{j:02}.json"
        if path.exists():
            continue
        e.configure(s)
        start = now()
        h = states[min(s["layers"], default=40)]
        for i in range(min(s["layers"], default=40), 40):
            layer = e.blocks[i]
            h = [e.b._call_decoder_layer(layer, x, None) for x in h]
            mx.eval(h)
        logits = e.logits(mx.concatenate([v[:, -1:] for v in h]))
        if not mx.all(mx.isfinite(logits)).item():
            raise ValueError("nonfinite logits")
        r = assess(mx.argmax(logits, axis=-1).tolist(), labels)
        dump(path, dict(**r, spec=s, seconds=now() - start))
        log(full=j, score=r["score"], seconds=round(now() - start, 1))


def rescore(a, e, data):
    """A quick development pass is not permitted to select a final adapter."""
    root = a.root / "individual"
    root.mkdir(exist_ok=True)
    start = len(data["train"][1])
    labels = data["dev"][1]
    indexes = range(start, start + len(labels))
    t = now()
    trials = sorted((a.root / "screen").glob("train-*.json"))
    if len(trials) != 88:
        raise ValueError("Incomplete grid")
    changed = 0
    for k, path in enumerate(trials):
        r = read(path)
        dest = root / path.name
        weights = path.with_suffix(".safetensors")
        if dest.exists():
            result = read(dest)
            if result["weight_sha"] != sha(weights) or result["dev_sha"] != sha(path):
                raise ValueError("Stale rescore")
        else:
            e.configure(r["spec"])
            e.restore(mx.load(str(weights)))
            begin = now()
            tokens = native(e, indexes)
            result = assess(tokens, labels)
            result.update(seconds=now() - begin, weight_sha=sha(weights), dev_sha=sha(path))
            audit = a.root / "audit" / path.name
            if audit.exists() and read(audit)["individual"] != tokens:
                raise ValueError("Native answers changed")
            dump(dest, result)
        changed += sum(x != y for x, y in zip(r["tokens"], result["tokens"], strict=True))
        if (k + 1) % 16 == 0 or k == 87:
            log(rescored=k + 1, changed=changed, seconds=round(now() - t, 2))


def shortlist(a):
    trials = [read(f) for f in sorted((a.root / "screen").glob("train-*.json"))]
    if len(trials) != 88:
        raise ValueError("Finish the grid before confirmation")
    if a.phase == "confirm":
        for r in trials:
            path = a.root / "screen" / (r["name"] + ".json")
            exact = read(a.root / "individual" / path.name)
            if exact["dev_sha"] != sha(path) or exact["weight_sha"] != sha(
                path.with_suffix(".safetensors")
            ):
                raise ValueError("Stale rank")
            r["score"] = exact["score"]
            r["tokens"] = exact["tokens"]
    base = {r["training"]: r for r in trials if r["policy"] == 0}
    expanded = [r for r in trials if r["policy"]]

    def cost(r):
        return len(r["spec"]["layers"]) * (r["spec"]["width"] - 8)

    chosen = []
    # Include the best eight-expert setting, then the strongest remaining pairs.
    first = max(base, key=lambda i: base[i]["score"])
    ranked = sorted(expanded, key=lambda r: (-r["score"], -base[r["training"]]["score"], cost(r)))
    chosen.append(next(r for r in ranked if r["training"] == first))
    for r in ranked:
        if all(x["training"] != r["training"] and x["policy"] != r["policy"] for x in chosen):
            chosen.append(r)
        if len(chosen) == 4:
            break
    return [r for z in chosen for r in (base[z["training"]], z)]


def validate(a, e, data, tok):
    if a.phase == "full":
        start = len(data["train"][1])
        labels = data["dev"][1]
        policies = [setting()] + [
            setting(range(i, i + 4), w, scale, comp)
            for i in (20, 24, 28, 32, 36)
            for w, scale, comp in [(12, 0.4, 0.5), (16, 1.0, 1.0)]
        ]
        full(e, range(start, start + len(labels)), policies, labels, a.root / "screen")
        return
    ids, labels = data["confirm"]
    start = len(data["train"][1]) + len(data["dev"][1])
    indexes = range(start, start + len(labels))
    dest = a.root / "confirmation"
    dest.mkdir(exist_ok=True)
    picks = shortlist(a)
    if (a.root / "locked.json").exists():
        raise ValueError("Final selection already locked")
    scores = []
    for r in picks:
        combined = []
        for seed in (83490, 83491):
            tag = f"{r['name']}-{seed}"
            path = dest / (tag + ".json")
            weights = (
                a.root / "screen" / (r["name"] + ".safetensors")
                if seed == 83490
                else dest / (tag + ".safetensors")
            )
            if path.exists():
                previous = read(path)
                if previous["weights"] != sha(weights) or previous["spec"] != r["spec"]:
                    raise ValueError("Confirmation inputs changed")
                combined.append(previous["score"])
                continue
            t = now()
            e.configure(r["spec"])
            if seed == 83490:
                e.restore(mx.load(str(weights)))
                if native(e, range(len(data["train"][0]), start)) != r["tokens"]:
                    raise ValueError("Dev replay changed")
            else:
                e.train(data["train"][1], r["steps"], r["lr"], seed)
                mx.save_safetensors(str(weights), e.params())
            out = assess(native(e, indexes), labels)
            dump(
                path,
                dict(**out, spec=r["spec"], seed=seed, weights=sha(weights), seconds=now() - t),
            )
            combined.append(out["score"])
            log(confirm=tag, score=out["score"], seconds=round(now() - t, 1))
        scores.append((sum(combined), r))
    lock = {}
    for kind in ("control", "expanded"):
        subset = [(score, r) for score, r in scores if bool(r["policy"]) == (kind == "expanded")]
        score, r = max(
            subset,
            key=lambda pair: (
                pair[0],
                pair[1]["spec"]["start"],
                -len(pair[1]["spec"]["layers"]) * (pair[1]["spec"]["width"] - 8),
            ),
        )
        tag = r["name"] + "-83491"
        lock[kind] = dict(tag=tag, pooled=score, **read(dest / (tag + ".json")))
    lock["model"] = model_identity(e.b, e.cfg)
    lock["data"] = {
        split: sha(a.root / (split + ".jsonl")) for split in ["train", "dev", "confirm", "test"]
    }
    check_finalists(e, tok, ids, lock, a.root)
    dump(a.root / "locked.json", lock)
    log(locked=[lock[k]["tag"] for k in ("control", "expanded")])


class DecisionBackend(MLXStreamingBackend):
    """Apply both width and adapters on the last prompt position and generation only."""

    split_decode = False

    def _set_adapters_enabled(self, enabled):
        if not self.split_decode:
            return super()._set_adapters_enabled(enabled)
        for _, _, mod in self._iter_lora_wrappers():
            mod.adapter_enabled = enabled and self.switches[id(mod)]

    def _call_decoder_layer(self, blk, h, mask, *, input_ids=None, cache=None):
        forward = super()._call_decoder_layer
        if self.split_decode and id(blk) in self.by_layer and h.shape[1] > 1:
            width = blk.mlp.expanded_k
            mods = self.by_layer[id(blk)]
            flags = [m.adapter_enabled for m in mods]
            try:
                blk.mlp.expanded_k = 8
                for m in mods:
                    m.adapter_enabled = False
                left = forward(blk, h[:, :-1], None, input_ids=input_ids[:, :-1], cache=cache)
            finally:
                blk.mlp.expanded_k = width
                for m, flag in zip(mods, flags, strict=True):
                    m.adapter_enabled = flag
            right = forward(blk, h[:, -1:], None, input_ids=input_ids[:, -1:], cache=cache)
            return mx.concatenate([left, right], axis=1)
        return forward(blk, h, mask, input_ids=input_ids, cache=cache)

    def enable_decision(self):
        self.by_layer = {id(layer): [] for layer in self.suffix_layers.values()}
        self.switches = {}
        for i, _, mod in self._iter_lora_wrappers():
            self.by_layer[id(self.suffix_layers[i])].append(mod)
            self.switches[id(mod)] = mod.adapter_enabled
        self.split_decode = True


def check_finalists(e, tok, prompts, lock, root):
    """Exercise generation's prompt split, adapter switches and projection before test."""
    from layerstream.generation import Session

    b = e.b
    e.cfg.cache.cache_dir = str(root / "session-check" / digest(lock))
    Path(e.cfg.cache.cache_dir).mkdir(parents=True, exist_ok=True)
    for arm in ("control", "expanded"):
        b.split_decode = False
        r = lock[arm]
        e.configure(r["spec"])
        path = root / "confirmation" / (r["tag"] + ".safetensors")
        if sha(path) != r["weights"]:
            raise ValueError("Weights changed")
        e.restore(mx.load(str(path)))
        b.enable_decision()
        e.c.eval()
        session = Session(b, e.cfg, tok)
        answers = session.generate(prompts, digest(arm, r["weights"], r["spec"]), 1)
        if answers != [[y] for y in r["tokens"]]:
            raise ValueError("Individual replay disagrees with LayerStream generation")
        log(verified=arm, questions=len(prompts), stats=session.stats)
    b.split_decode = False


def test_locked(a, e, data, tok):
    from layerstream.generation import Session

    lock = read(a.root / "locked.json")
    b = e.b
    cfg = e.cfg
    if lock["model"] != model_identity(b, cfg) or any(
        sha(a.root / (s + ".jsonl")) != val for s, val in lock["data"].items()
    ):
        raise ValueError("Study changed after confirmation")
    if (a.root / "test-results.json").exists():
        raise ValueError("Holdout retired")
    prompts, labels = data["test"]
    cfg.cache.cache_dir = str(a.root / "generation" / digest("decision-v1", lock))
    Path(cfg.cache.cache_dir).mkdir(parents=True, exist_ok=True)
    outputs = {}
    for arm in ["stock", "control", "expanded", "ablation"]:
        b.split_decode = False
        if arm == "stock":
            e.configure(setting())
            variant = None
        else:
            r = lock["expanded" if arm == "ablation" else arm]
            e.configure(r["spec"])
            path = a.root / "confirmation" / (r["tag"] + ".safetensors")
            if sha(path) != r["weights"]:
                raise ValueError("Weights changed")
            e.restore(mx.load(str(path)))
            if arm == "ablation":
                for layer in e.blocks.values():
                    layer.mlp.expanded_k = 8
            else:
                start = len(data["train"][1]) + len(data["dev"][1])
                if native(e, range(start, start + len(data["confirm"][0]))) != r["tokens"]:
                    raise ValueError("Confirmation replay failed")
            variant = digest("decision-v1", arm, r["weights"], r["spec"])
        b.enable_decision()
        e.c.eval()
        t = now()

        def update(**kw):
            if kw.get("phase") == "Frozen layers 1/20":
                log(arm=arm, passes=kw["generation"]["prefix_passes"], seconds=round(now() - t, 1))

        session = Session(b, cfg, tok, update=update)
        answers = session.generate(prompts, variant, 2)
        correct = [
            int(len(x) == 2 and x[0] == y and x[1] in session.stop)
            for x, y in zip(answers, labels, strict=True)
        ]
        outputs[arm] = dict(
            score=sum(correct),
            correct=correct,
            answers=answers,
            stats=session.stats,
            capped=sum(x[-1] not in session.stop for x in answers),
            seconds=round(now() - t, 2),
        )
        log(finished=arm, seconds=outputs[arm]["seconds"], hits=session.stats["hits"])
    dump(a.root / "test-results.json", outputs)
    log(scores={k: v["score"] for k, v in outputs.items()})


def audit(a, e, data):
    """Compare the accelerated proxy to native replay and independent fresh suffix forwards."""
    b = e.b
    start = len(data["train"][1])
    labels = data["dev"][1]
    ids = data["dev"][0]
    rows = range(start, start + len(labels))
    dest = a.root / "audit"
    dest.mkdir(exist_ok=True)
    snapshots = mx.load(str(e.cache / "boundary.safetensors"))
    tests = [read(a.root / "screen" / "fixed-000.json"), *shortlist(a)]
    # Independent fresh first 20 layers for the spot checks; no saved history.
    picked = [0, 7, 11, 17, 22, 26, 31, 40]
    xs = [mx.array([ids[i]], dtype=mx.int32) for i in picked]
    emb = b._load_embedding_only()
    fresh = [mx.tile(emb(x), (1, 1, b._hc_count)) for x in xs]
    mx.eval(fresh)
    del emb
    for i in range(K):
        layer = b._load_single_layer(i)
        layer.eval()
        fresh = [
            b._call_decoder_layer(layer, h, None, input_ids=x)
            for h, x in zip(fresh, xs, strict=True)
        ]
        mx.eval(fresh)
        del layer
    if any(
        not mx.array_equal(x, snapshots[str(j + start)]).item()
        for x, j in zip(fresh, picked, strict=True)
    ):
        raise ValueError("Boundary cache mismatch")
    log(fresh_boundary=len(fresh))
    for r in tests:
        path = dest / (r["name"] + ".json")
        if path.exists():
            continue
        b.split_decode = False
        e.configure(r["spec"])
        if "training" in r:
            e.restore(mx.load(str(a.root / "screen" / (r["name"] + ".safetensors"))))
        fast = e.predict(slice(start, start + len(labels)))
        if fast != r["tokens"]:
            raise ValueError("Saved development result did not reproduce")
        t = now()
        ref = native(e, rows)
        individual_s = now() - t
        # Use ordinary QSA and recurrent caches from scratch, including the full prompt.
        checks = []
        for split in (True, False):
            if split:
                b.enable_decision()
            else:
                b.split_decode = False
            values = []
            for j, h, x in zip(picked, fresh, xs, strict=True):
                for i, layer in e.blocks.items():
                    h = b._call_decoder_layer(
                        layer, h, None, input_ids=x, cache=b._generation_cache(layer)
                    )
                mx.eval(h)
                values.append(h[:, -1:])
            cand = mx.argmax(e.logits(mx.concatenate(values)), axis=-1).tolist()
            checks.append(cand)
        raw = [ref[j] for j in picked]
        if raw != checks[0]:
            raise ValueError("Native cached result differs from fresh individual evaluation")
        result = dict(
            setting=r["name"],
            fast=sum(x == y for x, y in zip(fast, labels)),
            native=sum(x == y for x, y in zip(ref, labels)),
            changed=sum(x != y for x, y in zip(fast, ref)),
            full_changed=sum(x != y for x, y in zip(raw, checks[1])),
            individual_s=round(individual_s, 2),
            fast_s=r["eval_s"],
        )
        dump(
            path,
            dict(
                **result,
                fast_tokens=fast,
                individual=ref,
                fresh=checks[0],
                always_on=checks[1],
                spot=picked,
            ),
        )
        log(**result)
    b.split_decode = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "phase",
        choices=["rescore", "audit", "full", "probe", "prepare", "screen", "confirm", "test"],
    )
    a = p.parse_args()
    with _cache_access(a.root, False):
        check_phase(a.root, a.phase)
        b, cfg, tok, data = init(a)
        bind_study(a.root, model_identity(b, cfg))
        ids = data["train"][0] + data["dev"][0] + data["confirm"][0]
        cache = prepare(a, b, cfg, ids)
        if a.phase != "prepare":
            sweep(a, b, cfg, tok, data, cache)


if __name__ == "__main__":
    main()
