"""Measure layer-39 replay of previously generated Sushi answers.

A diagnostic only. A teacher-forced match after the first mismatch is never
counted as reusable. Compare against independent greedy output for each model.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

from layerstream import deepseek_eval as ev
from layerstream.backends.deepseek_stq import _state, _view
from layerstream.config import RunConfig
from layerstream.deepseek_answers import model_stamp
from layerstream.deepseek_data import Encoder, check_overlap, prepare_dataset, verify_receipt


def compare(old, new):
    common = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    return dict(
        old_tokens=len(old),
        new_tokens=len(new),
        prefix=common,
        identical=old == new,
        old_next=old[common : common + 1],
        new_next=new[common : common + 1],
    )


def read_report(path, *, allow_limit=False):
    data = json.loads(path.read_text())
    samples = data["samples"]
    allowed = {"stop", "length"} if allow_limit else {"stop"}
    if not samples or any(r["response"]["finish_reason"] not in allowed for r in samples):
        raise ValueError("Expected a nonempty bank of completed answers")
    return data


def compare_reports(base, final, encoder):
    if base["launch"]["binary_hash"] != final["launch"]["binary_hash"]:
        raise ValueError("Runner mismatch")
    for key in ("runner", "context", "legacy", "memory", "isolated_text"):
        if base["launch"]["body"][key] != final["launch"]["body"][key]:
            raise ValueError(f"Runner setting changed: {key}")
    if ("--no-mtp" in base["launch"]["command"]) != ("--no-mtp" in final["launch"]["command"]):
        raise ValueError("Decoding mode changed")
    if base["model_stamp"] != final["model_stamp"]:
        raise ValueError("Model stamp mismatch")
    for a, b in zip(base["samples"], final["samples"], strict=True):
        if (a["question_id"], a["prompt"]) != (b["question_id"], b["prompt"]):
            raise ValueError("Unmatched questions")
        ids = []
        for row in (a, b):
            tokens = encoder.encoder.ids(row["response"]["text"])
            if len(tokens) != row["response"]["completion_tokens"]:
                raise ValueError("Check tokenizer and response boundaries")
            ids.append(tokens)
        result = compare(*ids)
        truncated = b["response"]["finish_reason"] == "length"
        result["prefix_lower_bound"] = truncated and result["prefix"] == len(ids[1])
        if truncated:
            result["identical"] = None if result["prefix_lower_bound"] else False
        yield dict(
            question=a["question_id"],
            seconds=b["response"]["elapsed_sec"],
            truncated=truncated,
            **result,
        )


def replay(args, base, root, encoder):
    import mlx.core as mx
    from exl3_mlx import block, hc
    from exl3_mlx import stqtrain as engine
    from exl3_mlx.precision import require_tier_a

    from layerstream.deepseek_tail import forward

    class Model(engine.Model):
        def load_row(self, entry, n, comp=None):
            return _state(mx, entry, n)

    start = time.monotonic()
    require_tier_a()
    mx.set_memory_limit(20 << 30)
    mx.set_cache_limit(64 << 20)
    mx.reset_peak_memory()
    block.set_lora_round("sushi")
    block.set_fast(prefetch=4, lazy_decode=True)
    pack = dict(
        base_identity=ev.identity(root),
        suffix=ev.suffix_identity(root),
        prefix=ev.prefix_identity(root),
        engine_semantics=engine.ENGINE_SEMANTICS,
    )
    raw = json.loads((root / "config.json").read_text())
    c = raw.get("text_config", raw)

    def load(run):
        cfg = RunConfig.load(run / "run_config.json")
        record = json.loads((run / "deepseek_states.json").read_text())
        if cfg.boundary_layer != 39 or any(record.get(k) != v for k, v in pack.items()):
            raise ValueError("Incompatible layer, pack or engine")
        ds = prepare_dataset(
            cfg.data,
            encoder,
            val_data_path=cfg.val_data,
            max_seq_len=cfg.max_seq_len,
            seed=cfg.seed,
        )
        verify_receipt(record, ds, ev.row_key)
        return cfg, record, ds

    _, record, ds = load(args.cache)
    rows = []
    held = []
    for r in base["samples"]:
        response = r["response"]
        if response["completion_tokens"] > 2048:
            raise ValueError("Use a smaller bank for this diagnostic")
        ex = encoder.encode(dict(prompt=r["prompt"], completion=response["text"]), r["question_id"])
        if ev.row_key(ex) not in record["validation"]:
            raise ValueError("The exact answer must be held out in the cache")
        entry = args.cache / "states" / ex.cache_key
        f = entry / "state.safetensors"
        if ev.sha(f) != record["states"][ex.cache_key]:
            raise ValueError("State checksum mismatch")
        ev._verify_state(f, len(ex.input_ids) - 1, c)
        row = ev.row(ex, entry)
        targets = ex.input_ids[row["loss_start"] : -1]
        if len(targets) != response["completion_tokens"] or list(targets) != encoder.encoder.ids(
            response["text"]
        ):
            raise ValueError("Answer tokens differ from the cached continuation")
        rows.append(row)
        held.append(ex)
    check_overlap(ds.train, held)
    if not rows or sum(len(r["input_ids"]) for r in rows) > 4096:
        raise ValueError("Use one to 4096 total tokens")
    variants = [("base", None, 0, None)]
    for run in args.runs:
        cfg, _, training = load(run)
        check_overlap(training.train + training.val, held)
        folder = run / "exported_adapters/deepseek"
        meta = ev.checked_adapter(folder, root, cfg)
        variants.append((run.name, folder, cfg.lora_alpha / cfg.lora_rank, meta["adapter_sha256"]))

    with tempfile.TemporaryDirectory() as tmp:
        _view(root, Path(tmp), last_only=True)
        model = Model(Path(tmp), layers=(39,), boundary=39)
        sites = ("wq_a", "wo_b")
        print(
            json.dumps(
                dict(
                    setup_s=time.monotonic() - start,
                    states_bytes=sum(
                        (r["entry"] / "state.safetensors").stat().st_size for r in rows
                    ),
                )
            ),
            flush=True,
        )
        for name, folder, scale, digest in variants:
            t = time.monotonic()
            if folder:
                lora = engine.tensors_to_lora(
                    engine.load_tensors(folder / "adapter.safetensors"), model.layers, sites
                )
            else:
                lora = engine.init_lora(model.weights, model.layers, sites, 4, 42)
            ys, ps, tape = forward(model, rows, lora, scale)
            mx.eval(*ys, *ps)
            del tape
            elapsed = time.monotonic() - t
            result = []
            for y, p, row, ex in zip(ys, ps, rows, held, strict=True):
                pos = row["loss_start"]
                hidden = hc.final_collapse(y, p, model.norm, model.cfg["rms_norm_eps"])[pos - 1 :]
                pred = []
                for i in range(0, len(hidden), 64):
                    logits = (hidden[i : i + 64] @ model.head.T).astype(mx.float32)
                    if not mx.all(mx.isfinite(logits)).item():
                        raise FloatingPointError("Non-finite logits")
                    pred.extend(mx.argmax(logits, axis=-1).tolist())
                targets = ex.input_ids[pos:]
                if len(pred) != len(targets) or targets[-1] != encoder.encoder.eos:
                    raise ValueError("Invalid causal shift")
                diffs = [i for i, (x, z) in enumerate(zip(pred, targets, strict=True)) if x != z]
                result.append(
                    dict(
                        question=ex.example_id,
                        tokens=len(targets) - 1,
                        prefix=diffs[0] if diffs else len(targets) - 1,
                        eos_verified=not diffs,
                        first_changes=[
                            dict(index=i, old=targets[i], predicted=pred[i]) for i in diffs[:5]
                        ],
                        disagreements_on_original_path=len(diffs),
                        predictions=pred,
                    )
                )
            peak = mx.get_peak_memory() / 2**30
            if peak > 20:
                raise MemoryError("Replay exceeded budget")
            print(
                json.dumps(
                    dict(
                        run=name,
                        digest=digest,
                        seconds=time.monotonic() - t,
                        block_s=elapsed,
                        peak_gib=peak,
                        results=result,
                    )
                ),
                flush=True,
            )
            del ys, ps, y, p, hidden, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--runs", type=Path, nargs="*", default=[])
    parser.add_argument("--compare", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if not args.cache and not args.compare:
        parser.error("Supply a validation cache or paired greedy reports")
    if args.runs and not args.cache:
        parser.error("--runs requires --cache")
    base = read_report(args.base)
    if model_stamp(args.model) != base["model_stamp"]:
        parser.error("Use the same local model pack as the base report")
    encoder = Encoder(args.model)
    for file in args.compare:
        print(
            json.dumps(
                dict(
                    file=str(file),
                    changes=list(
                        compare_reports(base, read_report(file, allow_limit=True), encoder)
                    ),
                )
            )
        )
    if args.cache:
        replay(args, base, args.model, encoder)


if __name__ == "__main__":
    main()
