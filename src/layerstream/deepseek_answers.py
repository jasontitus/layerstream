"""Compare greedy DeepSeek generations sequentially on a single local Sushi worker."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from . import deployment
from .config import RunConfig
from .deepseek_data import Encoder, prepare_dataset, verify_receipt
from .deepseek_eval import row_key
from .evaluator import _query_openai_endpoint
from .livecodebench import load, prompt
from .supervisor import JobSupervisor
from .telemetry import json_file
from .trainer import _atomic_write_json


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check_questions(cfg, rows):
    from .eval_guard import Guard

    return (rows if isinstance(rows, Guard) else Guard(rows)).scan(cfg)


def check_bank(cfg, run, rows):
    check_questions(cfg, rows)
    tok = Encoder(Path(cfg.model).expanduser())
    ds = prepare_dataset(
        cfg.data, tok, val_data_path=cfg.val_data, max_seq_len=cfg.max_seq_len, seed=cfg.seed
    )
    verify_receipt(json_file(run / "deepseek_states.json", {}), ds, row_key)


def model_stamp(root):
    stamps = {}
    for p in sorted(root.iterdir()):
        if p.suffix in (".json", ".safetensors"):
            st = p.stat()
            stamps[p.name] = (st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns)
    return _digest([str(root.resolve()), stamps])


def answer(sup, plan, query, cache, stamp, tokens):
    """Load the selected model only on first miss. Preserve each completed answer."""
    # Launcher fingerprints include the run directory and port. Base answers should
    # survive a new training run. Bind to the runner and actual weight hashes instead.
    settings = {k: plan["body"][k] for k in ("source", "memory", "legacy", "context")}
    key = _digest(
        [
            "deepseek-lcb-v2",
            stamp,
            plan["binary_hash"],
            plan["hashes"],
            settings,
            query,
            tokens,
            0,
            False,
        ]
    )
    path = cache / f"{key}.json"
    if path.is_symlink():
        raise ValueError("Linked answer entry")
    if path.exists():
        hit = json_file(path, {})
        if hit.get("checksum") != _digest([key, hit.get("response")]):
            raise ValueError("Damaged DeepSeek answer entry")
        return hit["response"], True

    info = deployment.status(sup)
    if info["state"] == "idle":
        deployment.handle(
            sup, "start", dict(plan["body"], fingerprint=plan["fingerprint"], replace=None)
        )
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            info = deployment.status(sup)
            if info["state"] != "starting":
                break
            time.sleep(1)
    if info["state"] != "serving" or info.get("fingerprint") != plan["fingerprint"]:
        raise RuntimeError(
            f"Sushi could not load the selected model. {info.get('tail', 'Check the local server log')}"
        )
    if len(info["models"]) != 1:
        raise ValueError("Expected a dedicated single-model Sushi server")
    model = info["models"][0]
    result = _query_openai_endpoint(
        f"http://127.0.0.1:{info['port']}/v1",
        model,
        query,
        max_tokens=tokens,
        temperature=0,
        timeout=3600,
        direct=True,
    )
    if result["reported_model"] != model:
        raise ValueError("Unexpected model in Sushi response")
    if result["finish_reason"] in ("stop", "length"):
        _atomic_write_json(path, dict(response=result, checksum=_digest([key, result])))
    return result, False


def compare(args):
    if not 1 <= args.count <= 20 or not 1 <= args.tokens <= 16384:
        raise ValueError("Use 1–20 questions and 1–16384 output tokens")
    if not 1024 <= args.port <= 65534:
        raise ValueError("Choose a start port in 1024–65534 for two consecutive loopback ports")
    run = args.run_dir.expanduser().resolve()
    sup = JobSupervisor(run.parent.parent)
    run = sup.studio_run(str(run))
    cfg = RunConfig.load(run / "run_config.json")
    if cfg.quant_mode not in ("stq_175", "stq_270") or not (run / "exported_adapters/deepseek").is_dir():
        raise ValueError("Choose a completed DeepSeek layer-39 run")
    rows = load(args.source)[: args.count]
    check_bank(cfg, run, load(args.source, entire=True))
    stamp = model_stamp(Path(cfg.model).expanduser())
    plans = {}
    for label in ("base", "final"):
        body = dict(
            run_dir=str(run),
            runner="sushi",
            isolated_text=True,
            source=label,
            # The base connection can still be in TIME_WAIT after Sushi exits.
            port=args.port + int(label == "final"),
            context=args.tokens + 2048,
            memory=args.memory,
            legacy=args.ssd_budget,
        )
        from .deepseek_eval import sha

        preview = deployment.handle(sup, "preview", body)
        plans[label] = dict(
            preview, body=body, binary_hash=sha(Path(deployment.executable("sushi")))
        )
    cache = run.parent / ".deepseek-answers"
    if cache.is_symlink():
        raise ValueError("Refusing a linked answer cache")
    cache.mkdir(mode=0o700, exist_ok=True)
    job = run / "evaluations" / str(time.time_ns())
    job.mkdir(parents=True, mode=0o700)
    print(job, flush=True)
    record = dict(
        id=job.name,
        state="running",
        created=time.time(),
        pid=os.getpid(),
        total=2 * len(rows),
        done=0,
        request=dict(engine="Sushi · LiveCodeBench v6", tokens=args.tokens, direct=True),
    )
    results = {}
    reused = 0

    def update(**fields):
        record.update(fields, updated_at=time.time())
        _atomic_write_json(job / "status.json", record)

    try:
        for label, plan in plans.items():
            samples = []
            comparisons = []
            results[label] = dict(comparisons=comparisons)
            update(phase=f"Generating {label}", answer_preview=results, variant=label)
            try:
                for i, row in enumerate(rows):
                    query = prompt(row)
                    response, hit = answer(sup, plan, query, cache, stamp, args.tokens)
                    reused += int(hit)
                    samples.append(
                        dict(
                            index=i, prompt=query, question_id=row["question_id"], response=response
                        )
                    )
                    comparisons.append(
                        dict(
                            prompt=query,
                            output=response["text"],
                            tokens=response["completion_tokens"],
                            truncated=response["finish_reason"] != "stop",
                            question_id=row["question_id"],
                        )
                    )
                    update(done=record["done"] + 1, answers_reused=reused)
                    print(
                        label,
                        row["question_id"],
                        response["finish_reason"],
                        response["completion_tokens"],
                        "cached" if hit else "generated",
                        flush=True,
                    )
            finally:
                deployment.shutdown(sup)
            _atomic_write_json(
                job / f"{label}.json", dict(samples=samples, launch=plan, model_stamp=stamp)
            )
        report = dict(
            scores=results,
            rows=len(rows),
            dropped=0,
            answers_only=True,
            dataset="LiveCodeBench v6",
            answers_reused=reused,
            model_stamp=stamp,
        )
        _atomic_write_json(job / "report.json", report)
        record.pop("answer_preview", None)
        update(state="completed", phase="complete")
    except BaseException as exc:
        update(state="failed", error=str(exc) or type(exc).__name__)
        raise
    return 0
