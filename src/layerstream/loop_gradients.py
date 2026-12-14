"""First-update gradient reuse for deterministic, single-row DeepSeek microbatches."""

import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from safetensors.numpy import load_file, save_file

from .deepseek_eval import sha
from .progression import digest, pack_stamp


def binding(trainer, args, mode, mlx_version, engine_dir):
    """Keep the initial state and objective fixed. Only optimizer settings and row mix may vary."""
    cfg = asdict(trainer.cfg)
    if trainer.step or cfg["steps"] != 1 or cfg["rows_per_pass"] != 1:
        raise ValueError("Gradient reuse requires one update from initial weights")
    if any(cfg[k] for k in ("anchor_dropout", "cot_elision_prob", "ret_frac")):
        raise ValueError("Disable stochastic training for gradient reuse")
    for key in ("lr", "lora_lr", "gate_lr_mult", "gm_lr_mult", "rows_per_step"):
        cfg.pop(key)
    engine = sorted(Path(engine_dir).rglob("*.py"))
    return digest(
        dict(
            config=cfg,
            depth=args.depth,
            mode=mode,
            mlx=mlx_version,
            model=pack_stamp(args.model),
            base=sha(args.adapter / "loop.json"),
            engine=[(str(path.relative_to(engine_dir)), sha(path)) for path in engine],
            bridge=sha(Path(__file__).with_name("deepseek_loops.py")),
            bank=sha(Path(__file__)),
        )
    )


def row_key(bound, row):
    data = {k: v for k, v in row.items() if k not in ("id", "entry")}
    return digest([bound, data, sha(row["entry"] / "receipt.json")])


def memo(folder, key, compute, *, require=False):
    dest = folder / key
    if dest.exists():
        recv = json.loads((dest / "receipt.json").read_text())
        path = dest / "gradient.safetensors"
        if (
            recv["key"] != key
            or recv["sha"] != sha(path)
            or recv["digest"] != digest([key, recv["sha"], recv["metrics"]])
        ):
            raise ValueError("Corrupt gradient receipt")
        return load_file(path), recv["metrics"], True
    if require:
        raise ValueError("Missing gradient in cached-only mode")
    grads, metrics = compute()
    metrics = json.loads(json.dumps(metrics, default=lambda x: x.item(), allow_nan=False))
    folder.mkdir(parents=True, exist_ok=True)
    size = sum(v.nbytes for v in grads.values())
    if shutil.disk_usage(folder).free < 4 * 2**30 + size:
        raise RuntimeError("Insufficient space for gradient cache")
    stage = Path(tempfile.mkdtemp(prefix="pending-", dir=folder))
    path = stage / "gradient.safetensors"
    save_file(grads, path)
    h = sha(path)
    receipt = dict(key=key, sha=h, metrics=metrics, digest=digest([key, h, metrics]))
    (stage / "receipt.json").write_text(json.dumps(receipt, allow_nan=False))
    stage.rename(dest)
    return grads, metrics, False


def install(trainer, args, mode, mlx_version, engine_dir, log):
    """Cache before accumulation. Native clipping, Adam and export still run on each mix."""
    bound = binding(trainer, args, mode, mlx_version, engine_dir)
    model = trainer.m
    original = model.rows_grads_fn
    head = trainer._head

    def tagged_head(rows, metrics, **options):
        fn = head(rows, metrics, **options)
        fn.row_metrics = metrics
        return fn

    def row_grads(rows, lora, scale, head_fn, **options):
        if len(rows) != 1 or model.passes != args.depth or trainer.step:
            raise ValueError("Unexpected gradient state")
        key = row_key(bound, rows[0])

        def compute():
            start = len(head_fn.row_metrics)
            [(_, info)] = original(rows, lora, scale, head_fn, **options)
            if info["route_flips_recompute"] or len(head_fn.row_metrics) != start + 1:
                raise RuntimeError("Inconsistent gradient replay")
            return info["loop_grads"], head_fn.row_metrics[-1]

        grads, metrics, hit = memo(
            args.cache / "gradients", key, compute, require=args.gradient_bank == "only"
        )
        if hit:
            head_fn.row_metrics.append(metrics)
        log("row_gradient", key=key, cached=hit)
        return [({}, dict(loop_grads=grads, route_flips_recompute=0))]

    trainer._head = tagged_head
    model.rows_grads_fn = row_grads
