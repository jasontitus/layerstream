"""Re-score immutable checkpoints, isolated from the training worker and its final report."""

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from .backends import create_backend
from .config import RunConfig
from .data import SimpleTokenizerAdapter, _ByteFallbackTokenizer, prepare_dataset
from .eval_guard import Guard, words
from .evaluator import run_external_engine_evaluation
from .quant_cache import PackedBoundaryCache
from .telemetry import Sampler, json_file
from .trainer import _atomic_write_json, _cache_access, _check_local_weights


def checkpoints(run):
    result = []
    for folder in sorted((run / "checkpoints").glob("step-*")):
        if not folder.name[5:].isdigit() or folder.is_symlink():
            continue
        state = json_file(folder / "state.json", {})
        step = int(folder.name[5:])
        if state.get("step") == step and any(
            (folder / file).is_file()
            for file in ("adapters.safetensors", "adapter.safetensors", "trainable.safetensors")
        ):
            result.append(dict(step=step, name=folder.name, path=str(folder)))
    return sorted(result, key=lambda c: c["step"])


def _adapter_file(backend, run, choice):
    if choice == "final":
        file = (
            run
            / "exported_adapters"
            / (
                "mlx_adapter/adapters.safetensors"
                if backend.name == "mlx"
                else "peft/adapter_model.safetensors"
            )
        )
    else:
        valid = {c["name"] for c in checkpoints(run)}
        if choice not in valid:
            raise ValueError("Checkpoint unavailable or pruned")
        file = (
            run
            / "checkpoints"
            / choice
            / ("adapters.safetensors" if backend.name == "mlx" else "adapter.safetensors")
        )
    if not file.is_file() or not file.resolve().is_relative_to(run.resolve()):
        raise ValueError(f"No local adapter weights for {choice}")
    return file


def restore(backend, run, choice):
    file = _adapter_file(backend, run, choice)
    audit = backend.warmstart_weights(file)
    if not (audit.get("copied") or audit.get("copied_tensors")) or any(
        v for k, v in audit.items() if k.startswith("skipped")
    ):
        raise ValueError(f"Incomplete checkpoint {choice}: {audit}")
    return hashlib.sha256(file.read_bytes()).hexdigest()


def token_scores(b, cache, example, chunk):
    """Compute scores at shifted supervised positions without materializing the full sequence head."""
    indices = np.flatnonzero(np.asarray(example.labels[1:]) != -100)
    labels = np.array(example.labels[1:], dtype=np.int32)[indices]
    if not len(labels):
        raise ValueError("No supervised tokens")
    losses, pred = [], []
    if b.name == "mlx":
        import mlx.core as mx
        import mlx.nn as nn

        h = b._forward_container(b._get_cached_mx(cache, example.cache_key))[0]
        for i in range(0, len(labels), chunk):
            logits = b.container.head(
                mx.take(h, mx.array(indices[i : i + chunk].astype(np.int32)), axis=0)
            ).astype(mx.float32)
            ce = nn.losses.cross_entropy(logits, mx.array(labels[i : i + chunk]), reduction="none")
            losses.extend(ce.tolist())
            pred.extend(mx.argmax(logits, axis=-1).tolist())
        b._check_memory_limit("studio evaluation")
    else:
        import torch

        with torch.no_grad():
            x = (
                torch.from_numpy(cache.get(example.cache_key))
                .unsqueeze(0)
                .to(b.device, dtype=b.compute_dtype)
            )
            h = b._norm_module()(
                b._forward_suffix_pre_norm(x, use_ckpt=False, loop_passes=1, anchor_only=False)
            )[0]
            for i in range(0, len(labels), chunk):
                logits = b.causal_lm.lm_head(h[indices[i : i + chunk].tolist()]).float()
                y = torch.tensor(labels[i : i + chunk], device=b.device, dtype=torch.long)
                losses.extend(
                    torch.nn.functional.cross_entropy(logits, y, reduction="none").tolist()
                )
                pred.extend(logits.argmax(-1).tolist())
    if not all(map(math.isfinite, losses)):
        raise ValueError("Non-finite test loss")
    return labels.tolist(), losses, pred


def score(backend, cache, rows, tok, cfg, enabled, n_generate, tick):
    backend._set_adapters_enabled(enabled)
    count = exact = total = answer_total = answer_count = 0
    comparisons = []
    close = getattr(tok, "qwen4", False) and tok.encode("</think>")
    for i, row in enumerate(rows):
        actual, loss, pred = token_scores(
            backend, cache, row, max(1, min(cfg.ce_chunk_tokens, 128))
        )
        start = len(close) if close and actual[: len(close)] == close else 0
        end = len(loss) - int(actual[-1] == tok.eos_token_id)
        answer_total += sum(loss[start:end])
        answer_count += max(0, end - start)
        total += sum(loss)
        count += len(loss)
        exact += actual == pred
        if i < n_generate:
            if backend.spec.model_type.startswith("inkling2"):
                raise ValueError("Inkling text generation is unavailable. Set generations to zero.")
            ids = row.input_ids[: next(i for i, x in enumerate(row.labels) if x != -100)]
            if not ids:
                raise ValueError("Generations require non-empty prompts")
            got = backend.generate_text(
                ids, max_new_tokens=cfg.eval.max_new_tokens, temperature=0, adapter_enabled=enabled
            )
            if not got:
                raise ValueError("Generation needs all prefix shards")
            truncated = len(got) >= cfg.eval.max_new_tokens and got[-1] != tok.eos_token_id
            comparisons.append(
                dict(
                    prompt=row.prompt_text,
                    expected=row.response_text,
                    output=tok.decode(got),
                    truncated=truncated,
                )
            )
            backend._set_adapters_enabled(enabled)
        tick()
    return dict(
        nll=total / count,
        answer_nll=answer_total / answer_count if answer_count else None,
        exact=exact,
        count=len(rows),
        supervised_tokens=count,
        comparisons=comparisons,
    )


def _identities(rows):
    """Canonical template-stripped, word-normalized identities so chat-wrapped and plain prompts match."""
    from .lab import strip_chat_wrappers

    keys = set()
    for ex in rows:
        raw = ex.prompt_text.strip()
        if not raw:
            keys.add(("cache", ex.cache_key))
            continue
        unwrapped = strip_chat_wrappers(raw)
        w = words(unwrapped)
        keys.add(("words", w) if w else ("raw", " ".join(raw.casefold().split())))
    return keys


def evaluate(run, job, request, update, sampler):
    from .generation import Session, answer_bank, prompt_ids, supports
    from .lab import strip_chat_wrappers

    cfg = RunConfig.load(run / "run_config.json")
    answers_only = request.get("answers_only", False)
    if not isinstance(answers_only, bool):
        raise ValueError("Invalid answers-only setting")
    engine = request.get("engine", "builtin")
    if engine != "builtin" and answers_only:
        raise ValueError("Answers-only uses built-in Qwen4, Inkling 2 Mini, Qwen2 or Llama MLX")
    if engine != "builtin":
        cfg.eval.engine = engine
        cfg.eval.server_url = request.get("server_url") or None
        cfg.eval.server_model = request.get("server_model") or None
        cfg.eval.prompt_file = request.get("prompt_file") or None
        if request.get("answer_tokens") is not None:
            cfg.eval.max_new_tokens = int(request["answer_tokens"])
            if not 1 <= cfg.eval.max_new_tokens <= 65536:
                raise ValueError("Use 1–65536 tokens per external answer")
        cfg.eval.custom_command = request.get("custom_command") or None
        cfg.eval.lm_eval_tasks = request.get("tasks") or cfg.eval.lm_eval_tasks
        cfg.validate()
        update(phase=engine)

        previews = []

        def generated(item, done, total):
            if done <= 32:
                previews.append(
                    dict(
                        prompt=item["prompt"],
                        output=item["response"]["text"],
                        truncated=item["response"]["finish_reason"] != "stop",
                    )
                )
            update(
                phase="Generating answers",
                done=done,
                total=total,
                answer_preview={engine: {"comparisons": previews}},
            )

        report = run_external_engine_evaluation(
            cfg,
            json_file(run / "export_manifest.json", {}),
            job,
            timeout=3600 if request.get("answer_tokens") else 120,
            direct=request.get("direct") is True,
            on_answer=generated,
            limit=request.get("limit"),
            score=request.get("score", "exact"),
            allow_paid_cloud=request.get("allow_paid_cloud") is True,
        )
        if report.get("status") not in ("ok", "completed", "success"):
            raise ValueError(
                str(report.get("message") or report.get("stderr_tail") or report)[:2000]
            )
        if request.get("managed_launch"):
            report["managed_launch"] = request["managed_launch"]
        return dict(external=report)
    if cfg.quant_mode in ("stq_175", "stq_270") and (run / "exported_adapters" / "deepseek").is_dir():
        if answers_only:
            raise ValueError("Built-in DeepSeek evaluation supports scoring only")
        from .deepseek_eval import evaluate as evaluate_deepseek

        return evaluate_deepseek(run, job, cfg, request, update, sampler)
    if (
        cfg.objective != "sft"
        or cfg.train_full_suffix
        or cfg.cache_only
        or cfg.quant_mode in ("stq_175", "stq_270")
    ):
        raise ValueError(
            "Fresh scoring supports ordinary suffix LoRA SFT on MLX and Torch. Use the recorded report or external engine for this run."
        )
    choices = list(dict.fromkeys(request.get("checkpoints") or ["final"]))
    if set(choices) - {"final"} - {c["name"] for c in checkpoints(run)}:
        raise ValueError("Checkpoint unavailable or pruned")
    if len(choices) > 6:
        raise ValueError("Compare at most six checkpoints")
    n = int(request.get("limit", 32))
    gen = int(request.get("generate", -1 if answers_only else 0))
    cfg.eval.max_new_tokens = int(request.get("tokens", 16))
    cfg.eval.temperature = 0
    if (
        not 1 <= n <= 10000
        or not -1 <= gen <= 10000
        or (answers_only and not gen)
        or not 1 <= cfg.eval.max_new_tokens <= 128
    ):
        raise ValueError("Choose 1–10000 rows and 1–128 generation tokens")
    if gen == -1:
        gen = n
    b = create_backend(
        cfg.backend,
        cfg.model,
        target_memory_gb=cfg.target_memory_gb,
        reserve_memory_gb=cfg.reserve_memory_gb,
    )
    sampler.backend = b
    tok = SimpleTokenizerAdapter.load(b.streamer.model_dir, b.spec.vocab_size)
    approx_tok = isinstance(getattr(tok, "impl", None), _ByteFallbackTokenizer)
    if approx_tok and (
        b.spec.vocab_size > 4096 or not (Path(cfg.model).expanduser() / "config.json").is_file()
    ):
        raise ValueError("Missing working local tokenizer for fresh evaluation")
    ds = prepare_dataset(
        cfg.data, tok, val_data_path=cfg.val_data, max_seq_len=cfg.max_seq_len, seed=cfg.seed
    )
    digest = json_file(run / "MANIFEST.json", {}).get("rows_digest_sha256")
    actual = hashlib.sha256("\n".join(x.cache_key for x in ds.train + ds.val).encode()).hexdigest()
    if digest and digest != actual:
        raise ValueError("Training or validation data changed since training")
    test = request.get("dataset")
    dropped = ds.dropped_overlong
    if test:
        if answers_only:
            questions, dropped = answer_bank(test, tok, cfg.max_seq_len)
        else:
            held = prepare_dataset(
                test,
                tok,
                split_validation=False,
                max_seq_len=cfg.max_seq_len,
                seed=cfg.seed,
            )
            questions, dropped = held.train, held.dropped_overlong
        overlap = _identities(ds.train + ds.val) & _identities(questions)
        if overlap:
            raise ValueError(
                f"Independent data overlaps training or validation by {len(overlap)} prompt(s)"
            )
        # Screen lexical/paraphrase/code leakage between independent holdout and train/val rows.
        protected_holdout = [
            dict(
                question_content=strip_chat_wrappers(q.prompt_text),
                reference=strip_chat_wrappers(q.response_text),
            )
            for q in questions
            if strip_chat_wrappers(q.prompt_text)
        ]
        if protected_holdout:
            corpus_prompts = [
                strip_chat_wrappers(x.prompt_text)
                for x in (ds.train + ds.val + questions)
                if strip_chat_wrappers(x.prompt_text)
            ]
            guard = Guard(protected_holdout, corpus_prompts=corpus_prompts)
            for idx, ex in enumerate(ds.train + ds.val, 1):
                role = "training" if idx <= len(ds.train) else "validation"
                r_idx = idx if idx <= len(ds.train) else idx - len(ds.train)
                cand_q = strip_chat_wrappers(ex.prompt_text)
                if cand_q or ex.response_text:
                    guard.check(
                        dict(prompt=cand_q, completion=ex.response_text),
                        f"{role} row {r_idx}",
                    )
        rows = questions[:n]
    else:
        rows = ds.val[:n]
    if not rows:
        raise ValueError("No evaluation rows within the sequence limit")
    k = cfg.boundary_layer
    # Reuse only cache rows whose model, boundary and token ids match.
    folder = Path(cfg.cache.cache_dir)
    if test:
        folder = run / (
            "test_boundaries"
            if Path(test).resolve() == (run / "test.jsonl").resolve()
            else "evaluation_cache"
        )
    gen = min(gen, len(rows))
    use_session = gen and supports(b, cfg)
    if not use_session and (answers_only or gen > 3):
        raise ValueError(
            "Answers-only and large generation banks require Qwen4, Inkling 2 Mini, Qwen2 or Llama MLX"
        )
    cache = None
    if answers_only:
        rows = rows[:gen]
    else:
        with _cache_access(folder, not test):
            cache = PackedBoundaryCache(
                folder,
                dict(
                    backend_family="hf-causal-lm",
                    boundary_layer=k,
                    hidden_size=b.spec.hidden_size,
                    model_sha256=b.streamer.identity_sha256(k),
                ),
                cache_dtype=cfg.cache.cache_dtype,
                group_size=cfg.cache.group_size,
                stem_ram_cache_gb=0,
                disk_quota_gb=cfg.cache.disk_quota_gb,
            )
            if Path(cfg.model).is_dir() and (test or (folder / "source_files.json").exists()):
                _check_local_weights(cache, b.streamer)
            if test:
                sampler.phase = "precache"
                b.precache_prefix(
                    rows, cache, k, on_progress=lambda p: update(phase=p.get("stage", "precache"))
                )
            for row in rows:
                if not cache.has(row.cache_key):
                    raise ValueError("Missing validation cache row")
                cache.get_bf16_u16(row.cache_key, verify_checksum=True)
    update(phase="loading")
    loaded = False

    def load_suffix():
        nonlocal loaded
        if not loaded:
            b.setup_suffix(k, cfg)
            if b.name == "torch":
                b.causal_lm.eval()
            elif b.name == "mlx":
                b.container.eval()
            loaded = True

    if not answers_only:
        load_suffix()
    preview_rows = {}

    def on_generation(**fields):
        if preview_rows:
            fields["answer_preview"] = preview_rows
        update(**fields)

    session = Session(b, cfg, tok, on_generation) if use_session else None
    results = {}
    total = (len(rows) + (gen if session and not answers_only else 0)) * (1 + len(choices))
    done = 0

    def tick():
        nonlocal done
        done += 1
        if done == total or done % max(1, total // 100) == 0:
            update(done=done, total=total)

    for label in ["base", *choices]:
        sampler.phase = label
        update(phase=label, done=done, total=total, variant=label)
        sha = None
        if label != "base":
            sha = (
                hashlib.sha256(_adapter_file(b, run, label).read_bytes()).hexdigest()
                if answers_only
                else restore(b, run, label)
            )

        def prepare(label=label, sha=sha):
            load_suffix()
            if label != "base" and restore(b, run, label) != sha:
                raise ValueError("Adapter changed during generation")

        result = (
            {}
            if answers_only
            else score(b, cache, rows, tok, cfg, label != "base", 0 if session else gen, tick)
        )
        if session:
            inputs = [prompt_ids(r, tok, direct=answers_only) for r in rows[:gen]]
            if answers_only:
                preview_rows[label] = {
                    "comparisons": [dict(prompt=r.prompt_text[:1600]) for r in rows[: min(gen, 32)]]
                }

            def show(index, tokens, complete, label=label):
                preview_rows[label]["comparisons"][index].update(
                    output=tok.decode(tokens),
                    pending=not complete and len(tokens) < cfg.eval.max_new_tokens,
                    truncated=not complete and len(tokens) == cfg.eval.max_new_tokens,
                )

            started = time.perf_counter()
            generated = session.generate(
                inputs,
                sha,
                cfg.eval.max_new_tokens,
                prepare=prepare if answers_only else None,
                preview=show if answers_only else None,
            )
            session.stats.setdefault("seconds", {})[label] = round(time.perf_counter() - started, 6)
            result["comparisons"] = []
            for r, ids in zip(rows[:gen], generated, strict=True):
                result["comparisons"].append(
                    dict(
                        prompt=r.prompt_text,
                        expected=r.response_text,
                        output=tok.decode(ids),
                        truncated=not ids or ids[-1] not in session.stop,
                        tokens=len(ids),
                    )
                )
                tick()
        result["sha256"] = sha
        results[label] = result
    return dict(
        scores=results,
        **(dict(generation=session.stats, answers_only=answers_only) if session else {}),
        **({"approximate_tokenizer": True} if approx_tok else {}),
        dropped=dropped,
        rows=len(rows),
        overlap=bool(_identities(ds.train) & _identities(rows)),
        dataset=test or "Validation",
        digest=hashlib.sha256("".join(x.cache_key for x in rows).encode()).hexdigest(),
    )


def main(job, *, on_progress=None):
    run = job.parent.parent
    record = json_file(job / "status.json")

    def update(**kwargs):
        record.update(kwargs, updated_at=time.time())
        _atomic_write_json(job / "status.json", record)
        if on_progress:
            on_progress(record)

    try:
        update(state="running", pid=os.getpid(), phase="loading")
        with Sampler(job) as sampler:
            result = evaluate(run, job, record["request"], update, sampler)
        _atomic_write_json(job / "report.json", result)
        record.pop("answer_preview", None)
        update(state="completed", phase="complete")
    except Exception as exc:
        update(state="failed", error=str(exc))
        raise


if __name__ == "__main__":
    main(Path(sys.argv[1]))
