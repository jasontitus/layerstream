"""Qwen4 BF16 n-gram study. See docs/qwen4-width-study.md for evaluation contracts."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path

from layerstream.backends.mlx_backend import MLXStreamingBackend
from layerstream.config import RunConfig
from layerstream.data import SimpleTokenizerAdapter, tokenize_records
from layerstream.generation import model_identity, prompt_ids
from layerstream.quant_cache import PackedBoundaryCache, token_row_key
from layerstream.qwen_pack import check_bf16
from layerstream.trainer import _cache_access

BOUNDARY = 38
now = time.monotonic


class WidthBackend(MLXStreamingBackend):
    def __init__(self, model, prefix):
        super().__init__(str(model), target_memory_gb=24, evict_page_cache=False)
        if self.spec.num_layers != 40 or not self._layer_kw_qwen4:
            raise ValueError("Requires a 40-layer Qwen4 model")
        self.prefix = prefix

    def _load_single_layer(self, layer_idx, rco_bits=None):
        layer = super()._load_single_layer(layer_idx, rco_bits)
        if layer.mlp.top_k != 8 or not layer.mlp.norm_topk_prob:
            raise ValueError("Expected normalized eight-expert routing")
        if layer_idx < BOUNDARY and self.prefix == 16:
            layer.mlp.expanded_k = 16
        return layer


def load(path, tok, split):
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    rows, dropped = tokenize_records(tok, "sft", 256, raw, split)
    if dropped or not rows or len(rows) != len(raw):
        raise ValueError("Unexpected row count")
    for row in rows:
        if row.response_text not in list("ABCDEFGH") or row.supervised_tokens != 2:
            raise ValueError("Expected a single letter and EOS")
    return rows


def prompt_row(row, tok):
    ids = prompt_ids(row, tok)
    return replace(
        row, input_ids=ids, labels=[-100] * len(ids), cache_key=token_row_key(ids), response_text=""
    )


def emit(**kw):
    print(json.dumps(kw), flush=True)


def precache(b, cache, rows):
    start = now()

    def progress(p):
        if p["completed_stages"] % 5 == 0:
            emit(stage=p["stage"], rows=p["rows"], seconds=round(now() - start, 2))

    result = b.precache_prefix(rows, cache, BOUNDARY, on_progress=progress)
    emit(cache_seconds=round(now() - start, 2), **result)


def prepare(a):
    check_bf16(a.model)
    tok = SimpleTokenizerAdapter.load(a.model)
    train = load(a.data / "train.jsonl", tok, "train")
    dev = load(a.data / "dev.jsonl", tok, "validation")
    keys = [tuple(prompt_ids(row, tok)) for row in train + dev]
    if len(keys) != len(set(keys)) or len({row.group_id for row in train + dev}) != len(keys):
        raise ValueError("Overlapping prompts")
    b = WidthBackend(a.model, a.prefix)
    cfg = RunConfig(
        model=str(a.model),
        data=str(a.data / "train.jsonl"),
        output_dir=str(a.output),
        backend="mlx",
        quant_mode="mlx_affine4",
        boundary_layer=BOUNDARY,
        grad_accum_steps=1,
        max_seq_len=256,
        lora_rank=4,
        lora_alpha=8,
        seed=1762,
        grad_checkpoint=False,
        learning_rate=0.0001,
        weight_decay=0.0,
    )
    binding = dict(
        model=model_identity(b, cfg),
        boundary=BOUNDARY,
        trained=8,
        active=a.prefix,
        policy="top8-mass-v1",
    )
    cache = PackedBoundaryCache(
        a.output / "cache" / f"prefix-{a.prefix}", binding, cache_dtype="bf16"
    )
    emit(prefix=a.prefix, train=len(train), dev=len(dev), binding=binding)
    precache(b, cache, train + [prompt_row(r, tok) for r in dev])
    return b, cfg, cache, tok, train, dev


def configure(b, cfg, recipe, expanded):
    from mlx.utils import tree_flatten

    cfg.target_modules = (
        ["q_proj", "k_proj", "v_proj", "o_proj"] if recipe == "attention" else ["gate"]
    )
    cfg.learning_rate = 0.02 if recipe == "scale" else 0.0001
    b.setup_suffix(BOUNDARY, cfg)
    if recipe == "scale":
        b.container.freeze()
    for idx, layer in b.suffix_layers.items():
        if idx in expanded:
            layer.mlp.expanded_k = 16
            if recipe == "scale":
                layer.mlp.extra_logit = b.mx.zeros((1,), dtype=b.mx.float32)
                layer.mlp.unfreeze(recurse=False, keys=["extra_logit"], strict=True)
    paths = sorted(b.lora_paths)
    if recipe != "attention" and paths != [(38, "mlp.gate"), (39, "mlp.gate")]:
        raise ValueError(f"Unexpected router targets {paths}")
    if recipe == "attention" and (
        not paths or any(not p.startswith(("linear_attn.", "self_attn.")) for _, p in paths)
    ):
        raise ValueError(f"Unexpected attention targets {paths}")
    params = dict(tree_flatten(b.container.trainable_parameters()))
    if not params or (
        recipe == "scale"
        and (len(params) != len(expanded) or not all(k.endswith(".extra_logit") for k in params))
    ):
        raise ValueError("Wrong trainable parameters")
    if recipe != "scale" and (
        len(params) != 2 * len(paths) or not all(k.endswith((".lora_a", ".lora_b")) for k in params)
    ):
        raise ValueError("Unexpected trainable weights")
    emit(
        recipe=recipe,
        expanded=expanded,
        paths=paths if recipe != "scale" else list(params),
        trainable=sum(x.size for x in params.values()),
    )
    return params


def predict(b, cache, rows):
    mx = b.mx
    b.container.eval()
    tokens = []
    for i in range(0, len(rows), 8):
        states = []
        for row in rows[i : i + 8]:
            h = b._get_cached_mx(cache, row.cache_key)
            last = b._forward_container(h)[:, -1, :]
            mx.eval(last)
            states.append(last)
        logits = b.container.head(mx.concatenate(states, axis=0)).astype(mx.float32)
        if not mx.all(mx.isfinite(logits)).item():
            raise ValueError("Nonfinite scores")
        tokens.extend(mx.argmax(logits, axis=-1).tolist())
    return tokens


def score(b, cache, tok, rows):
    t = now()
    preds = predict(b, cache, [prompt_row(row, tok) for row in rows])
    expected = [row.input_ids[-2] for row in rows]
    correct = [int(x == y) for x, y in zip(preds, expected, strict=True)]
    return dict(
        score=sum(correct),
        total=len(rows),
        correct=correct,
        tokens=preds,
        eval_s=round(now() - t, 3),
    )


def train(b, cfg, cache, rows):
    b.container.train()
    start = now()
    steps = []
    for i, ex in enumerate(rows, 1):
        s = b.train_step([ex], cache, step=i, total_steps=len(rows), config=cfg)
        if not all(math.isfinite(s[k]) for k in ("grad_norm", "loss")):
            raise ValueError("Nonfinite learning signal")
        steps.append({k: s[k] for k in ("loss", "grad_norm", "lora_lr")})
        if i % 40 == 0:
            emit(step=i, train_s=round(now() - start, 3), peak=s["peak_memory_gb"])
    if not any(r["grad_norm"] > 0 for r in steps):
        raise ValueError("No learning signal")
    return dict(train_s=round(now() - start, 3), steps=steps)


def dev_trials(a, b, cfg, cache, tok, train_rows, dev):
    from mlx.utils import tree_flatten

    base = [38, 39] if a.prefix == 16 else []
    for recipe in a.recipes:
        if recipe == "selective":
            if a.prefix != 8:
                raise ValueError("Selective expansion uses a stock prefix")
            for indices in ([38], [39], [38, 39]):
                configure(b, cfg, "attention", indices)
                b._set_adapters_enabled(False)
                metrics = score(b, cache, tok, dev)
                name = "select-" + "-".join(map(str, indices))
                save(a, name, metrics)
            continue
        if recipe == "scale" and a.prefix != 16:
            raise ValueError("Only use scale with expanded experts")
        params = configure(b, cfg, recipe, base)
        b._set_adapters_enabled(False)
        before = score(b, cache, tok, dev)
        stock = a.output / f"{a.prefix}-stock.json"
        if stock.exists() and (
            json.loads(stock.read_text())["study"] != a.study
            or json.loads(stock.read_text())["tokens"] != before["tokens"]
        ):
            raise ValueError("Untuned prediction drift across recipes")
        if not stock.exists():
            save(a, f"{a.prefix}-stock", before)
        if (a.output / (f"{a.prefix}-{recipe}.safetensors")).exists():
            raise FileExistsError("Choose a fresh study directory")
        result = train(b, cfg, cache, train_rows)
        after = score(b, cache, tok, dev)
        trained = dict(tree_flatten(b.container.trainable_parameters()))
        if trained.keys() != params.keys() or not any(
            (v != params[k]).any().item() for k, v in trained.items()
        ):
            raise ValueError("No trainable weights changed")
        name = f"{a.prefix}-{recipe}"
        b.mx.save_safetensors(str(a.output / (name + ".safetensors")), trained)
        if recipe == "scale":
            result["scales"] = {k: (2 * b.mx.sigmoid(x)).item() for k, x in trained.items()}
        save(a, name, dict(**after, **result, sha256=digest(a.output / (name + ".safetensors"))))


def save(a, name, result):
    result.update(prefix=a.prefix, recipe=name, study=a.study)
    with (a.output / (name + ".json")).open("x") as f:
        json.dump(result, f, indent=2)
    emit(
        **{
            k: v
            for k, v in result.items()
            if k not in ("steps", "tokens", "correct", "study", "stock", "tuned")
        }
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trial_id(a, b, cfg):
    return dict(
        model=model_identity(b, cfg),
        train=digest(a.data / "train.jsonl"),
        dev=digest(a.data / "dev.jsonl"),
        boundary=BOUNDARY,
        seed=cfg.seed,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        policy="top8-mass-v1",
    )


def lock_selection(a):
    """Select a single common recipe using only the dev scores for both widths."""
    scores = {}
    for width in (8, 16):
        for arm in ("stock", "attention", "router"):
            name = f"{width}-{arm}"
            row = json.loads((a.output / f"{name}.json").read_text())
            if row["study"] != a.study or row["prefix"] != width or row["recipe"] != name:
                raise ValueError("Mismatched study settings")
            if arm != "stock" and row["sha256"] != digest(a.output / f"{name}.safetensors"):
                raise ValueError("Adapter checksum mismatch")
            scores[width, arm] = row["score"]
    if not any(
        scores[w, arm] > scores[w, "stock"] for w in (8, 16) for arm in ("attention", "router")
    ):
        raise ValueError("No dev improvement. Keep the test sealed.")
    chosen = max(("attention", "router"), key=lambda arm: sum(scores[w, arm] for w in (8, 16)))
    lock = dict(
        study=a.study,
        recipe=chosen,
        test=digest(a.data / "test.jsonl"),
        weights={str(w): digest(a.output / f"{w}-{chosen}.safetensors") for w in (8, 16)},
    )
    path = a.output / "locked.json"
    if path.exists():
        if json.loads(path.read_text()) != lock:
            raise ValueError("Selection changed after lock")
    else:
        with path.open("x") as f:
            json.dump(lock, f, indent=2)
    return chosen


def final(a, b, cfg, cache, tok, train_rows, dev):
    from layerstream.generation import Session

    chosen = lock_selection(a)
    if (a.output / f"{a.prefix}-test.json").exists():
        raise ValueError("This holdout was already graded")
    path = a.output / f"{a.prefix}-{chosen}.safetensors"
    params = configure(b, cfg, chosen, [38, 39] if a.prefix == 16 else [])
    weights = b.mx.load(str(path))
    if params.keys() != weights.keys() or any(
        v.shape != weights[k].shape for k, v in params.items()
    ):
        raise ValueError("Adapter mismatch")
    b.container.load_weights(list(weights.items()), strict=False)
    b._set_adapters_enabled(True)
    reference = json.loads((a.output / f"{a.prefix}-{chosen}.json").read_text())
    if score(b, cache, tok, dev)["tokens"] != reference["tokens"]:
        raise ValueError("Reload did not reproduce dev predictions")
    test = load(a.data / "test.jsonl", tok, "test")
    rows = train_rows + dev + test
    if len(set(tuple(prompt_ids(r, tok)) for r in rows)) != len(rows) or len(
        set(r.group_id for r in rows)
    ) != len(rows):
        raise ValueError("Holdout overlap")
    prompts = [prompt_ids(r, tok) for r in test]
    cfg.cache.cache_dir = str(cache.dir)
    result = dict(chosen=chosen, total=len(test))
    for arm, sha in [("stock", None), ("tuned", digest(path))]:
        t = now()

        def status(**kw):
            if kw.get("phase", "").endswith("/38") and kw["phase"].startswith("Frozen layers 1/"):
                emit(arm=arm, passes=kw["generation"]["prefix_passes"], seconds=round(now() - t, 2))

        sess = Session(b, cfg, tok, update=status)
        answers = sess.generate(prompts, sha, 2)
        correct = [
            int(len(x) == 2 and x[0] == row.input_ids[-2] and x[1] in sess.stop)
            for row, x in zip(test, answers, strict=True)
        ]
        result[arm] = dict(
            tokens=answers,
            correct=correct,
            score=sum(correct),
            capped=sum(x[-1] not in sess.stop for x in answers),
            eval_s=round(now() - t, 3),
            stats=sess.stats,
        )
    save(a, f"{a.prefix}-test", result)
    emit(
        prefix=a.prefix,
        stock_score=result["stock"]["score"],
        tuned_score=result["tuned"]["score"],
        total=len(test),
        stock_s=result["stock"]["eval_s"],
        tuned_s=result["tuned"]["eval_s"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--prefix", type=int, choices=[8, 16], required=True)
    p.add_argument(
        "--recipes", nargs="+", choices=["attention", "router", "scale", "selective"], default=[]
    )
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    if a.final and a.recipes:
        p.error("Final grading must run separately")
    if (a.prefix == 8 and "scale" in a.recipes) or (a.prefix == 16 and "selective" in a.recipes):
        p.error("Use scale with prefix 16 and selective with prefix 8")
    if len(a.recipes) != len(set(a.recipes)):
        p.error("Duplicate recipe")
    with _cache_access(a.output, False):
        run_study(a)


def run_study(a):
    if a.recipes and (a.output / "locked.json").exists():
        raise ValueError("Retire this holdout before tuning again")
    prepared = prepare(a)
    a.study = trial_id(a, *prepared[:2])
    if a.final:
        final(a, *prepared)
    else:
        dev_trials(a, *prepared)


if __name__ == "__main__":
    main()
