"""Experimental greedy preview on cached DeepSeek validation paths.

Use completed runs with the same held-out prompts and different candidate
completions. Only predictions on the generated path count. Stop at a cache
miss and use a full decoder for the rest.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

from . import deepseek_eval as ev
from .backends.deepseek_stq import _state, _view
from .config import RunConfig
from .deepseek_data import Encoder, check_overlap, prepare_dataset, verify_receipt


def follow(paths, eos):
    """Each path pairs real input tokens with unconstrained next-token argmaxes."""
    active = list(paths)
    result = []
    while active:
        i = len(result)
        choices = {pred[i] for _, pred in active}
        if len(choices) != 1:
            raise ValueError("Cached paths disagree at the same prefix. Use full generation.")
        token = choices.pop()
        if token == eos:
            return result, True
        result.append(token)
        active = [(ids, pred) for ids, pred in active if i < len(ids) and ids[i] == token]
    return result, False


def _bank(runs, root, encoder, engine):
    cfg_raw = json.loads((root / "config.json").read_text())
    config = cfg_raw.get("text_config", cfg_raw)
    expected = dict(
        base_identity=ev.identity(root),
        suffix=ev.suffix_identity(root),
        prefix=ev.prefix_identity(root),
        engine_semantics=engine.ENGINE_SEMANTICS,
    )
    rows, adapters, training, held = {}, [], [], []
    prompts = None
    for run in runs:
        cfg = RunConfig.load(run / "run_config.json")
        if Path(cfg.model).expanduser().resolve() != root or cfg.boundary_layer != 39:
            raise ValueError("Choose layer-39 runs from one DeepSeek pack")
        record = json.loads((run / "deepseek_states.json").read_text())
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError("DeepSeek pack or engine changed")
        ds = prepare_dataset(
            cfg.data,
            encoder,
            val_data_path=cfg.val_data,
            max_seq_len=cfg.max_seq_len,
            seed=cfg.seed,
        )
        verify_receipt(record, ds, ev.row_key)
        training.extend(ds.train)
        held.extend(ds.val)
        keys = []
        for ex in ds.val:
            entry = run / "states" / ex.cache_key
            row = ev.row(ex, entry)
            keys.append(tuple(ex.input_ids[: row["loss_start"]]))
            if ev.row_key(ex) in rows:
                continue
            if len(rows) >= 8 or len(ex.input_ids) > 128:
                raise ValueError("Preview supports up to 8 distinct paths of at most 128 tokens")
            file = entry / "state.safetensors"
            if ev.sha(file) != record["states"][ex.cache_key]:
                raise ValueError("DeepSeek validation state changed")
            ev._verify_state(file, len(ex.input_ids) - 1, config)
            rows[ev.row_key(ex)] = row
        if not keys or (prompts is not None and prompts != keys):
            raise ValueError("Use the same validation prompts in the same order")
        prompts = keys
        folder = run / "exported_adapters" / "deepseek"
        ev.checked_adapter(folder, root, cfg)
        adapters.append((str(run), folder, cfg.lora_alpha / cfg.lora_rank))
    check_overlap(training, held)
    return list(rows.values()), list(dict.fromkeys(prompts)), adapters


def _decode(model, rows, prompts, encoder, lora, scale, skip_prompt):
    import mlx.core as mx
    from exl3_mlx import hc
    from exl3_mlx import stqtrain as engine

    if skip_prompt:
        from .deepseek_tail import forward

        ys, ps, _ = forward(model, rows, lora, scale)
    else:
        hs, pres, state = model._load_rows(rows)
        layer = engine.Layer(model.weights[39], scale, keep_ffn_side=False)
        ys, ps, _ = layer.forward(hs, pres, lora[39], state)
    paths = {prompt: [] for prompt in prompts}
    for y, p, row in zip(ys, ps, rows, strict=True):
        ids, start = row["input_ids"], row["loss_start"]
        hidden = hc.final_collapse(y, p, model.norm, model.cfg["rms_norm_eps"])
        logits = (hidden[start - 1 :] @ model.head.T).astype(mx.float32)
        if not mx.all(mx.isfinite(logits)).item():
            raise FloatingPointError("Non-finite DeepSeek logits")
        pred = mx.argmax(logits, axis=-1).tolist()
        if len(pred) != len(ids) - start:
            raise ValueError("Incomplete DeepSeek predictions")
        paths[tuple(ids[:start])].append((ids[start:-1], pred))
    answers = []
    for index, options in enumerate(paths.values()):
        tokens, complete = follow(options, encoder.encoder.eos)
        text = encoder.encoder.tok.decode(tokens, skip_special_tokens=False)
        answers.append(dict(index=index, text=text, complete=complete))
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--expert-cache-gb", type=int, default=0, choices=range(9))
    parser.add_argument("--skip-prompt-experts", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    import mlx.core as mx
    from exl3_mlx import block
    from exl3_mlx import stqtrain as engine
    from exl3_mlx.precision import require_tier_a

    class Model(engine.Model):
        def load_row(self, entry, n, comp=None):
            return _state(mx, entry, n)

    require_tier_a()
    mx.set_memory_limit(20 << 30)
    mx.set_cache_limit(64 << 20)
    mx.reset_peak_memory()
    if args.expert_cache_gb:
        block.set_fast(expert_cache_gb=args.expert_cache_gb, prefetch=4, lazy_decode=True)
    first = RunConfig.load(args.runs[0] / "run_config.json")
    root = Path(first.model).expanduser().resolve()
    encoder = Encoder(root)
    rows, prompts, adapters = _bank(args.runs, root, encoder, engine)
    sites = ("wq_a", "wo_b")
    with tempfile.TemporaryDirectory() as tmp:
        _view(root, Path(tmp), last_only=True)
        model = Model(Path(tmp), layers=(39,), boundary=39)
        print(
            json.dumps(dict(setup_seconds=time.monotonic() - started, paths=len(rows))), flush=True
        )
        for cycle in range(args.repeat):
            for name, folder, scale in [("base", None, 0.0), *adapters]:
                t = time.monotonic()
                if folder is None:
                    lora = engine.init_lora(model.weights, model.layers, sites, 4, 42)
                else:
                    lora = engine.tensors_to_lora(
                        engine.load_tensors(folder / "adapter.safetensors"), model.layers, sites
                    )
                answers = _decode(
                    model, rows, prompts, encoder, lora, scale, args.skip_prompt_experts
                )
                peak = mx.get_peak_memory() / 2**30
                if peak > 20:
                    raise MemoryError("Preview exceeded the 20 GiB MLX budget")
                print(
                    json.dumps(
                        dict(
                            run=name,
                            cycle=cycle,
                            seconds=time.monotonic() - t,
                            answers=answers,
                            peak_gib=peak,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
