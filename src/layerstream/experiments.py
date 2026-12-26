"""Controlled LoRA trials. A queue runs only after an explicit launch or resume."""

from __future__ import annotations

import itertools
import json
import math
import re
import secrets
import statistics
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import datasets, nodes, warm
from .config import EvalConfig, RunConfig, resolve_model_spec
from .data import SimpleTokenizerAdapter, _ByteFallbackTokenizer, tokenize_records
from .hardware import detect_hardware
from .shards import SafetensorsShardStreamer
from .supervisor import _state, jobs
from .telemetry import LIVE, json_file
from .trainer import _atomic_write_json

MAX_TRIALS = 64
MAX_ROWS = 10000
BUSY = LIVE | {"queued"}
_LOCK = threading.RLock()


def _number(x, lo, hi, kind=int):
    value = kind(x)
    if isinstance(x, bool) or float(x) != value or not lo <= value <= hi:
        raise ValueError(f"Expected a {kind.__name__} in [{lo}, {hi}]")
    return value


def _series(values, default, lo, hi, kind=int):
    if not isinstance(values, list) or len(values) > MAX_TRIALS:
        raise ValueError("Use a short list of parameters")
    return list(dict.fromkeys(_number(x, lo, hi, kind) for x in (values or [default])))


def _allocate(weights, size):
    """Largest remainders give an exact integer allocation."""
    shares = {k: size * w / sum(weights.values()) for k, w in weights.items()}
    result = {k: int(s) for k, s in shares.items()}
    for k in sorted(weights, key=lambda k: result[k] - shares[k])[: size - sum(result.values())]:
        result[k] += 1
    if min(result.values()) == 0:
        raise ValueError("Increase steps so every selected collection contributes")
    return result


def _sample(pool, n, seed, common=None):
    # Identical rows are selected as controls in the same order for paired comparisons.
    keys = sorted(pool, key=lambda key: datasets.digest(f"{seed}:{key}"))
    if common is not None:
        keys.sort(key=lambda key: key in common)
    return [keys[i % len(keys)] for i in range(n)]


def _template(supervisor, request):
    root = supervisor.workspace_dir
    run = supervisor.studio_run(request["template"])
    cfg = RunConfig.load(run / "run_config.json")
    if (
        cfg.objective != "sft"
        or cfg.train_full_suffix
        or cfg.quant_mode in ("stq_175", "stq_270")
        or cfg.boundary_layer is None
    ):
        raise ValueError("Select a completed standard LoRA SFT run with a fixed boundary")
    if _state(run)[0].get("state") not in ("completed", "stopped"):
        raise ValueError("Wait for the selected training run to finish")
    path = root / Path(cfg.model).expanduser()
    if not path.is_dir() or not cfg.cache.cache_dir:
        raise ValueError("Trials need a local checkpoint and a retained boundary cache")
    cfg.model = str(path)
    cfg.cache.cache_dir = str(root / Path(cfg.cache.cache_dir).expanduser())
    cfg.cache_only = False
    cfg.require_cache = True
    cfg.warmstart_from = None
    cfg.tracker = "jsonl"
    cfg.cache.purge_prefix_shards = False
    cfg.batch_size = cfg.grad_accum_steps = 1
    # Recompute suffix residency on the worker. A large template host can
    # afford a larger pinned suffix than a smaller replay worker can.
    cfg.pin_suffix_layers = None
    cfg.freeze_lora_steps = 0
    cfg.early_stopping_patience = _number(request.get("patience", 0), 0, 1000)
    cfg.phone_gradient = False
    cfg.phone_target = ""
    cfg.native_workspace = None
    cfg.native_model = cfg.native_target = ""
    cfg.native_verify = True
    generate = request.get("generate_bank", False)
    if not isinstance(generate, bool):
        raise ValueError("Expected a generation toggle")
    from .config import supports_direct_answers
    if generate and (cfg.backend not in ("mlx", "auto") or not supports_direct_answers(resolve_model_spec(cfg.model).model_type)):
        raise ValueError("The answer bank requires an MLX Qwen4, Inkling 2 Mini, Qwen2 or Llama template")
    cfg.eval = EvalConfig(
        engine="builtin",
        compare_generations=generate,
        generate_bank=generate,
        max_new_tokens=_number(request.get("answer_tokens",16),1,128) if generate else 16,
        max_eval_samples=_number(request.get("questions", 8), 1, 32),
        eval_every_steps=_number(request.get("interval", 4), 1, MAX_ROWS),
    )
    cfg.save_every_steps = cfg.eval.eval_every_steps
    return cfg


def _inventory(cfg):
    path = Path(cfg.cache.cache_dir)
    binding = json_file(path / "binding.json", {}).get("binding", {})
    index = json_file(path / "index.json", {})
    model_id = SafetensorsShardStreamer(cfg.model).identity_sha256(cfg.boundary_layer)
    if (
        binding.get("model_sha256") != model_id
        or binding.get("boundary_layer") != cfg.boundary_layer
        or index.get("cache_dtype") != cfg.cache.cache_dtype
    ):
        raise ValueError("Cache identity, boundary or precision mismatch. Rebuild the cache.")
    return index["entries"]


def _collection(root, version, tok, limit, reserved):
    snapshot = datasets.open_version(root, version)
    info = snapshot["info"]
    if info["objective"] != "sft":
        raise ValueError("The experiment mixer accepts supervised examples only")
    records = iter(snapshot["rows"])
    result = {}
    for split in datasets.SPLITS:
        part = list(itertools.islice(records, info["counts"][split]))
        if not part:
            raise ValueError(f"Empty {split} split in {version}")
        result[split] = []
        for row in part:
            examples, dropped = tokenize_records(tok, "sft", limit, [row], "sample")
            if dropped or len(examples) != 1:
                raise ValueError(f"Check sequence limits and supervision for {version}")
            ex = examples[0]
            first = next(i for i, label in enumerate(ex.labels) if label != -100)
            if reserved.setdefault(("mask", ex.cache_key), first) != first:
                raise ValueError("Identical tokens have different supervision masks")
            prompt = ex.prompt_text.strip()
            identity = ("prompt", prompt) if prompt else ("text", ex.cache_key)
            groups = {identity, ("source", ex.group_id), ("tokens", ex.cache_key)}
            groups.update(
                ("source", str(row[k]))
                for k in ("document_id", "group_id", "source_id")
                if row.get(k)
            )
            for key in groups:
                if reserved.setdefault(key, split) != split:
                    raise ValueError(
                        "A prompt or source crosses training, validation or test splits across collections"
                    )
            result[split].append((ex.cache_key, row, identity))
    return result


def _plan(supervisor, request):
    cfg = _template(supervisor, request)
    mode = request.get("mode", "representative")
    if mode not in ("representative", "changed", "full"):
        raise ValueError("Unknown sampling mode")
    comparison = request.get("comparison", "mix")
    if comparison not in ("mix", "ablation", "versions"):
        raise ValueError("Choose mix, versions or ablation")
    weights = {v: _number(w, 1, 1000) for v, w in request["weights"].items()}
    bank = request["bank"]
    if not 1 <= len(weights) <= 12 or bank not in weights:
        raise ValueError("Select 1–12 collections and choose one of their question banks")
    if not all(isinstance(key, str) and re.fullmatch("[0-9a-f]{16}", key) for key in weights):
        raise ValueError("Invalid version")
    if comparison != "mix" and len(weights) < 2:
        raise ValueError("Choose at least two versions for comparison")
    if mode == "changed" and comparison != "versions":
        raise ValueError("Compare individual versions to prioritize changed examples")
    rates = _series(request.get("rates", []), cfg.learning_rate, 1e-10, 1.0, float)
    ranks = _series(request.get("ranks", []), cfg.lora_rank, 1, 512)
    seeds = _series(request.get("seeds", []), cfg.seed, 0, 2**31 - 1)
    nodes_allowed = list(dict.fromkeys(request.get("nodes", ["local"])))
    if not nodes_allowed or not set(nodes_allowed) <= (
        {"local"} | {n["name"] for n in nodes.workers(supervisor.workspace_dir)}
    ):
        raise ValueError("Choose registered workers")
    slots = _number(request.get("parallel", 1), 1, len(nodes_allowed))
    labels = {v: v[:7] for v in weights}
    if len(set(labels.values())) != len(labels):
        labels = {v: v for v in weights}
    groups = [("Mix", weights)]
    if comparison == "versions":
        groups = [(labels[v], {v: 1}) for v in [bank, *[k for k in weights if k != bank]]]
    elif comparison == "ablation":
        groups.extend(
            ("Without " + labels[v], {k: w for k, w in weights.items() if k != v}) for v in weights
        )
    if len(groups) * len(rates) * len(ranks) * len(seeds) > MAX_TRIALS:
        raise ValueError(f"Narrow the sweep to at most {MAX_TRIALS} trials")
    inventory = _inventory(cfg)
    tok = SimpleTokenizerAdapter.load(cfg.model, resolve_model_spec(cfg.model).vocab_size)
    if isinstance(tok.impl, _ByteFallbackTokenizer):
        raise ValueError("Choose a model with its local tokenizer for repeatable comparisons")
    reserved = {}
    pools = {}
    answers = {}
    for version in weights:
        collection = _collection(supervisor.workspace_dir, version, tok, cfg.max_seq_len, reserved)
        if version == bank:
            questions = collection["val"][: cfg.eval.max_eval_samples]
        pool = {}
        for key, row, prompt in collection["train"]:
            if comparison != "versions" and answers.setdefault(prompt, key) != key:
                raise ValueError(
                    "Different answers for one prompt. Use Compare versions instead of mixing."
                )
            pool[key] = row
        pools[version] = pool
    common = set.intersection(*(set(p) for p in pools.values()))
    if mode == "changed" and all(len(pool) == len(common) for pool in pools.values()):
        raise ValueError("The selected versions have identical training tokens")
    steps = _number(request.get("steps", 4), 1, MAX_ROWS)
    if mode == "full":
        steps = max(math.ceil(len(pools[k]) * sum(w.values()) / w[k]) for _, w in groups for k in w)
        if steps > MAX_ROWS:
            raise ValueError("Weights need over 10,000 rows per complete pass. Rebalance the mix.")
    if cfg.early_stopping_patience and mode == "full":
        raise ValueError("Disable early stopping to guarantee full coverage")
    if steps * len(groups) * len(seeds) * len(rates) * len(ranks) > _number(
        request.get("budget", 256), 1, 640000
    ):
        raise ValueError(
            "Planned updates exceed the step budget. Reduce the sweep or raise the budget."
        )
    cfg.steps = steps
    cfg.eval.eval_every_steps = min(cfg.eval.eval_every_steps, steps)
    cfg.save_every_steps = cfg.eval.eval_every_steps
    files = {"val.jsonl": datasets.encode(row for _, row, _ in questions)}
    required = {key for key, _, _ in questions}
    union = {}
    jobspecs = []
    draws = []
    size = 0
    for seed in seeds:
        for label, w in groups:
            allocation = _allocate(w, steps)
            records = []
            ids = []
            for version, count in allocation.items():
                keys = _sample(pools[version], count, seed, common if mode == "changed" else None)
                records.extend(pools[version][key] for key in keys)
                ids.extend(keys)
            required.update(ids)
            union.update(zip(ids, records))
            name = f"draw-{len(draws)}.jsonl"
            lines = []
            for record in records:
                line = datasets.encode([record])
                size += len(line.encode())
                if size > 64 * 1024**2:
                    raise ValueError("Reduce the experiment size. Draw files exceed 64 MiB.")
                lines.append(line)
            files[name] = "".join(lines)
            files[name + ".keys"] = json.dumps(ids)
            draws.append(
                dict(
                    label=label,
                    seed=seed,
                    counts=allocation,
                    unique=len(set(ids)),
                    changed=len(set(ids) - common) if mode == "changed" else None,
                )
            )
            for rank, rate in itertools.product(ranks, rates):
                jobspecs.append(
                    dict(
                        label=label,
                        seed=seed,
                        rank=rank,
                        rate=rate,
                        draw=name,
                        coverage=len(set(ids)),
                        attempts=[],
                        state="pending",
                    )
                )
    files["union.jsonl"] = datasets.encode(union.values())
    # Keep compatible adapter shapes and seeds contiguous for resident workers.
    jobspecs.sort(key=lambda t: (seeds.index(t["seed"]), ranks.index(t["rank"])))
    hits = [
        k
        for k in required
        if inventory.get(k, {}).get("quant_meta", {}).get("mode") == cfg.cache.cache_dtype
    ]
    plan = dict(
        config=cfg.to_dict(),
        template=str(request["template"]),
        bank=bank,
        weights=weights,
        mode=mode,
        comparison=comparison,
        parallel=slots,
        nodes=nodes_allowed,
        files={k: datasets.digest(v) for k, v in files.items()},
        draws=draws,
        trials=jobspecs,
        steps=steps,
        questions=len(questions),
        prompts=[
            (prompt if kind == "prompt" else "Text " + prompt[:8])[:240]
            for _, _, (kind, prompt) in questions
        ],
        cached=len(hits),
        needed=len(required),
        bytes=sum(inventory[k]["length"] for k in hits),
        missing=sorted(required - set(hits)),
        updates=steps * len(jobspecs),
    )
    if parent := request.get("recommendation_of"):
        source = _read(_directory(supervisor, parent))
        if _context(source) != _context(plan):
            raise ValueError("The source setup changed. Preview a new baseline first.")
        plan["recommendation_of"] = parent
    plan["signature"] = datasets.digest(json.dumps(plan, sort_keys=True, allow_nan=False))
    return plan, files


def _directory(supervisor, identifier):
    if not re.fullmatch("[0-9a-f]{16}", identifier):
        raise ValueError("Unknown experiment")
    path = supervisor.runs_root / ".experiments" / identifier
    if path.resolve() != path:
        raise ValueError("The experiment directory cannot be a link")
    return path


def _read(folder):
    record = json_file(folder / "plan.json")
    if not record or record.get("id") != folder.name:
        raise ValueError("Unknown experiment")
    return record


def _save(folder, record):
    _atomic_write_json(folder / "plan.json", record)


def _config(folder, plan, trial):
    cfg = RunConfig.from_dict(plan["config"])
    for key in ("val.jsonl", trial["draw"]):
        path = folder / key
        if (
            path.resolve().parent != folder
            or path.is_symlink()
            or datasets.digest(path.read_text()) != plan["files"][key]
        ):
            raise ValueError("Draw file changed. Preview a new experiment.")
    cfg.data = str(folder / trial["draw"])
    cfg.val_data = str(folder / "val.jsonl")
    cfg.seed = trial["seed"]
    cfg.lora_rank = trial["rank"]
    # Vary rank independently of the adapter's alpha/rank scaling.
    cfg.lora_alpha *= cfg.lora_rank / plan["config"]["lora_rank"]
    cfg.learning_rate = trial["rate"]
    if (
        not cfg.require_cache
        or cfg.warmstart_from
        or cfg.phone_gradient
        or cfg.native_workspace
        or cfg.eval.engine != "builtin"
        or cfg.cache.purge_prefix_shards
        or cfg.tracker != "jsonl"
    ):
        raise ValueError("Unsafe trial configuration")
    cfg.validate()
    return cfg


def _metrics(run):
    seen = Counter()
    last = {}
    bank = json_file(run / "questions.json", {})
    try:
        with (run / "events.jsonl").open() as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if item.get("event") == "train_step":
                    seen.update(item.get("row_ids") or [])
                elif item.get("event") == "validation":
                    last = item
    except FileNotFoundError:
        pass
    questions = last.get("questions") or []
    if not math.isfinite(last.get("nll") or 0) or any(
        q.get("nll") is None or not math.isfinite(q["nll"]) for q in questions
    ):
        last = {}
        questions = []
    evaluation = json_file(run / "eval_report.json", {}).get("builtin", {})
    return dict(
        **({"answers": evaluation.get("comparisons", [])} if evaluation.get("generation") else {}),
        used=len(seen),
        exposures=sum(seen.values()),
        nll=last.get("nll"),
        evaluated=last.get("step"),
        bank_id=bank.get("id"),
        exact=sum(q["exact"] for q in questions) if questions else None,
        questions=questions,
    )


def _refresh(supervisor, plan):
    changed = False
    for trial in plan["trials"]:
        if trial["state"] != "assigned":
            continue
        attempt = trial["attempts"][-1]
        run = supervisor.studio_run(attempt["path"], new=True)
        status, _ = _state(run)
        state = status["state"]
        if state == "unknown":
            state = "interrupted"
        if state in BUSY:
            continue
        if state in ("completed", "stopped"):
            trial.update(_metrics(run))
            trial["step"] = status.get("step", 0)
            trial["early_stopped"] = bool(status.get("early_stopped"))
        trial["state"] = state
        attempt["state"] = state
        attempt["error"] = status.get("error")
        changed = True
    return changed


def _workers(supervisor):
    root = supervisor.workspace_dir
    busy = set()
    if supervisor._children:
        busy.add("local")
    for run in supervisor.list_runs():
        if run["state"] in BUSY:
            busy.add(run["node"])
        if any(j.get("state") in LIVE for j in jobs(Path(run["run_dir"]))):
            busy.add("local")
    pool = [nodes.describe("local", detect_hardware(root).to_dict()), *nodes.workers(root)]
    # One worker per physical host by default, including aliases for this coordinator.
    busy_hosts = {
        n["host"] for n in pool if n["name"] in busy or n.get("current") or n.get("queued")
    }
    return [n for n in pool if n.get("online") and n["host"] not in busy_hosts]


def _dispatch(supervisor, folder, plan):
    active = sum(t["state"] == "assigned" for t in plan["trials"])
    if active >= plan["parallel"]:
        plan["waiting"] = ""
        return
    pool = [n for n in _workers(supervisor) if n["name"] in plan["nodes"]]
    if not pool:
        plan["waiting"] = "Selected workers are busy or offline"
        return
    last = {
        a["node"]: (t["rank"], t["seed"])
        for t in plan["trials"]
        for a in t["attempts"]
        if a.get("state") == "completed"
    }
    for index, trial in enumerate(plan["trials"]):
        if trial["state"] != "pending":
            continue
        cfg = _config(folder, plan, trial)
        compatible = warm.compatible(cfg)
        pool.sort(
            key=lambda n: (
                compatible
                and bool(n.get("resident"))
                and last.get(n["name"]) == (cfg.lora_rank, cfg.seed),
                compatible and bool(n.get("keep_warm")),
                n["hardware"]["accelerator_free_gb"],
            ),
            reverse=True,
        )
        issues = []
        for worker in pool:
            try:
                nodes.check_capacity(cfg, worker)
            except ValueError as exc:
                issues.append(f"{worker['name']} · {exc}")
                continue
            name = f"exp-{plan['id']}-{index + 1:02d}-{len(trial['attempts']) + 1}"
            run = supervisor.studio_run(supervisor.runs_root / name, new=True)
            if run.exists():
                raise ValueError("Trial output already exists. Inspect the workspace.")
            cfg.output_dir = str(run)
            node = worker["name"]
            trial["state"] = "assigned"
            trial["attempts"].append(dict(path=str(run), node=node, started=time.time()))
            plan["waiting"] = ""
            _save(folder, plan)
            try:
                supervisor.start(cfg, node=node)
            except Exception as exc:
                trial["state"] = "interrupted" if run.exists() else "failed"
                trial["attempts"][-1].update(state=trial["state"], error=str(exc))
                _save(folder, plan)
            return
        plan["waiting"] = " · ".join(issues)


def _tick(supervisor, folder):
    plan = _read(folder)
    changed = _refresh(supervisor, plan)
    if changed:
        _save(folder, plan)
    if plan["paused"] or not any(t["state"] == "pending" for t in plan["trials"]):
        return not plan["paused"] and any(t["state"] == "assigned" for t in plan["trials"])
    prev = plan.get("waiting")
    _dispatch(supervisor, folder, plan)
    if plan.get("waiting") != prev:
        _save(folder, plan)
    return True


def _loop(supervisor):
    while True:
        with _LOCK:
            active = supervisor.experiment_ids
            for identifier in list(active):
                folder = _directory(supervisor, identifier)
                try:
                    if not _tick(supervisor, folder):
                        active.discard(identifier)
                except Exception as exc:
                    active.discard(identifier)
                    plan = json_file(folder / "plan.json")
                    if plan:
                        plan.update(paused=True, waiting=str(exc))
                        _save(folder, plan)
            if not active:
                supervisor.experiment_thread = None
                return
        time.sleep(2)


def _activate(supervisor, identifier):
    if not hasattr(supervisor, "experiment_ids"):
        supervisor.experiment_ids = set()
    supervisor.experiment_ids.add(identifier)
    if (
        not getattr(supervisor, "experiment_thread", None)
        or not supervisor.experiment_thread.is_alive()
    ):
        supervisor.experiment_thread = threading.Thread(
            target=_loop, args=(supervisor,), daemon=True
        )
        supervisor.experiment_thread.start()


def _comparisons(plan):
    # Do not compare unrelated banks, early-stopped runs, or different optimizer settings.
    controls = {}
    results = []
    for t in plan["trials"]:
        if (
            t["state"] != "completed"
            or t.get("early_stopped")
            or t.get("evaluated") != plan["steps"]
            or not t.get("bank_id")
            or not t.get("questions")
            or len(t["questions"]) != plan["questions"]
            or t.get("nll") is None
        ):
            continue
        key = (t["seed"], t["rank"], t["rate"], t["bank_id"])
        if t["label"] == plan["trials"][0]["label"]:
            controls[key] = t
            continue
        if key not in controls:
            continue
        base = controls[key]
        if len(base["questions"]) != len(t["questions"]):
            continue
        delta = [round(b["nll"] - a["nll"], 6) for a, b in zip(base["questions"], t["questions"])]
        gen_delta = None
        nll_gen_disagree = False
        if base.get("answers") and t.get("answers") and len(base["answers"]) == len(t["answers"]):
            def _ans_matches(rows):
                return sum(
                    not r.get("adapter_truncated", True)
                    and str(r.get("adapter_output", "")).strip() == str(r.get("expected", "")).strip()
                    for r in rows
                )

            gen_delta = _ans_matches(t["answers"]) - _ans_matches(base["answers"])
            nll_diff = round(t["nll"] - base["nll"], 6)
            nll_gen_disagree = (nll_diff < -1e-4 and gen_delta < 0) or (
                nll_diff > 1e-4 and gen_delta > 0
            )
        t_exact = t.get("exact", sum(bool(q.get("exact")) for q in t["questions"]))
        base_exact = base.get("exact", sum(bool(q.get("exact")) for q in base["questions"]))
        entry = dict(
            label=t["label"],
            seed=t["seed"],
            rate=t["rate"],
            rank=t["rank"],
            difference=round(t["nll"] - base["nll"], 6),
            exact=t_exact - base_exact,
            better=sum(d < 0 for d in delta),
            worse=sum(d > 0 for d in delta),
            delta=delta,
        )
        if gen_delta is not None:
            entry["generated_exact_delta"] = gen_delta
            entry["nll_generation_disagreement"] = nll_gen_disagree
        results.append(entry)
    return results


def _variant_ranking(plan, comparisons):
    """Rank data variants across matched (seed, rank, rate) controls so poison versions are visible."""
    if not plan.get("trials"):
        return []
    control_label = plan["trials"][0]["label"]
    by_label = defaultdict(list)
    for comp in comparisons:
        by_label[comp["label"]].append(comp)
    summary = [
        dict(
            label=control_label,
            is_control=True,
            paired=len({(c["seed"], c["rank"], c["rate"]) for c in comparisons}),
            mean_nll_delta=0.0,
            mean_exact_delta=0.0,
            disagreements=0,
        )
    ]
    for label, rows in by_label.items():
        summary.append(
            dict(
                label=label,
                is_control=False,
                paired=len(rows),
                mean_nll_delta=round(statistics.fmean(r["difference"] for r in rows), 6),
                mean_exact_delta=round(statistics.fmean(r["exact"] for r in rows), 4),
                disagreements=sum(bool(r.get("nll_generation_disagreement")) for r in rows),
            )
        )
    summary.sort(key=lambda item: (item["mean_nll_delta"], -item["mean_exact_delta"], item["label"]))
    return summary


def _report(supervisor, folder):
    plan = _read(folder)
    if _refresh(supervisor, plan):
        _save(folder, plan)
    report = {k: v for k, v in plan.items() if k not in ("config", "files", "missing")}
    report["paused"] = (
        plan["id"] not in getattr(supervisor, "experiment_ids", set()) or plan["paused"]
    )
    report["comparisons"] = _comparisons(plan)
    report["variant_ranking"] = _variant_ranking(plan, report["comparisons"])
    for trial in report["trials"]:
        if trial["state"] == "assigned":
            status, _ = _state(Path(trial["attempts"][-1]["path"]))
            trial["step"] = status.get("step", 0)
    return report


def _context(plan):
    """Keep template, optimizer, supervision, sampled task and held-out data fixed."""
    cfg = plan["config"].copy()
    cfg.pop("early_stopping_patience", None)
    return (
        plan["template"],
        cfg,
        plan["bank"],
        plan["files"]["val.jsonl"],
        plan["questions"],
        tuple(plan["weights"].items()),
        plan["mode"],
        plan["comparison"],
        plan["steps"],
    )


def _observations(plan):
    """Require every variant at a seed. A failed variant must not improve the mean."""
    labels = {t["label"] for t in plan["trials"]}
    grouped = defaultdict(dict)
    for t in plan["trials"]:
        if (
            t["state"] != "completed"
            or t.get("early_stopped")
            or t.get("step") != plan["steps"]
            or t.get("evaluated") != plan["steps"]
            or t.get("exposures") != plan["steps"]
            or t.get("used") != t["coverage"]
            or not t.get("bank_id")
            or len(t.get("questions", [])) != plan["questions"]
            or t.get("nll") is None
            or not math.isfinite(t["nll"])
        ):
            continue
        arm = (t["rank"], t["rate"])
        draw = plan["files"][t["draw"]]
        grouped[t["bank_id"], arm, t["seed"]][t["label"]] = draw, t["nll"]
    for (bank, arm, seed), results in grouped.items():
        if labels == results.keys():
            draws, losses = zip(*(results[k] for k in sorted(labels)))
            yield bank, arm, seed, draws, statistics.fmean(losses)


def _probe(reference, attempted):
    """One parameter at a time. Never increase rank beyond the measured reference."""
    rank, rate = reference
    for candidate in ((rank, rate / 2), (rank, rate * 2), (max(rank // 2, 1), rate)):
        if 1e-10 <= candidate[1] <= 1 and candidate not in attempted:
            return candidate
    # Refine the nearest intervals on either side of the current rate.
    neighbors = sorted(
        (v for r, v in attempted if r == rank and v != rate), key=lambda v: abs(math.log(v / rate))
    )
    for neighbor in neighbors:
        candidate = rank, math.sqrt(neighbor * rate)
        if abs(math.log(candidate[1] / rate)) >= 0.01 and candidate not in attempted:
            return candidate
    raise ValueError("Local search exhausted. Choose a wider sweep or change the training data.")


def _recommend(plan, history, budget):
    """Return a paired, budgeted next experiment. Never enqueue work here."""
    if any(t["state"] in ("pending", "assigned") for t in plan["trials"]):
        raise ValueError("Finish or cancel the current queue before requesting a recommendation")
    source = list(_observations(plan))
    if not source:
        raise ValueError(
            "Need one full set of completed variants at a shared seed and question bank"
        )
    bank, reference, *_ = source[0]
    variants = len({t["label"] for t in plan["trials"]})
    cost = 2 * variants * plan["steps"]
    budget = _number(budget, 1, 640000)
    pairs = min(3, budget // cost, MAX_TRIALS // (2 * variants))
    if pairs < 1:
        raise ValueError(f"Allow at least {cost} updates for one matched pair across all variants")
    attempts = set()
    used_seeds = set()
    scores = defaultdict(dict)
    contributors = set()
    context = _context(plan)
    for record in itertools.chain([plan], history):
        if _context(record) != context:
            continue
        for trial in record["trials"]:
            if trial.get("bank_id") not in (None, bank):
                continue
            attempts.add((trial["rank"], trial["rate"]))
            used_seeds.add(trial["seed"])
        for bid, arm, seed, draws, loss in _observations(record):
            if bid != bank or seed in scores[arm]:
                continue
            # At most one observation per seed, even after repeats or retries.
            scores[arm][seed] = (draws, loss)
            contributors.add(record["id"])

    def params(arm):
        return dict(rank=arm[0], rate=arm[1])

    comparisons = []
    for arm, runs in scores.items():
        # A Cartesian product of two varying dimensions would exceed the pair budget.
        if arm == reference or (arm[0] != reference[0] and arm[1] != reference[1]):
            continue
        deltas = [
            loss - scores[reference][seed][1]
            for seed, (draws, loss) in runs.items()
            if seed in scores[reference] and scores[reference][seed][0] == draws
        ]
        n = len(deltas)
        if not n:
            continue
        mean = statistics.fmean(deltas)
        stderr = statistics.stdev(deltas) / math.sqrt(n) if n > 1 else None
        # A conservative search heuristic. These are repeated looks at the same bank.
        decision = "repeat"
        if n >= 3:
            if mean + 2 * stderr < 0:
                decision = "advance"
            elif mean - 2 * stderr > 0 or n >= 6:
                decision = "retain"
        comparisons.append(
            dict(**params(arm), paired=n, difference=mean, stderr=stderr, decision=decision)
        )

    comparisons.sort(key=lambda x: (x["difference"], x["rank"], x["rate"]))
    leader = reference
    best = next((x for x in comparisons if x["decision"] == "advance"), None)
    repeat = next((x for x in comparisons if x["decision"] == "repeat"), None)
    if best:
        leader = (best["rank"], best["rate"])
    if repeat and not best:
        challenger = (repeat["rank"], repeat["rate"])
        reason = "The difference is uncertain. Repeat the comparison with fresh paired seeds."
        pairs = min(pairs, (3 if repeat["paired"] < 3 else 6) - repeat["paired"])
    else:
        challenger = _probe(leader, attempts)
        reason = (
            "A challenger improved matched validation loss. Test its next neighbor."
            if best
            else "Keep the reference and test an untried neighboring setting."
        )

    seed = (max(used_seeds) + 1) % (2**31)
    seeds = []
    while len(seeds) < pairs:
        if seed not in used_seeds:
            seeds.append(seed)
        seed = (seed + 1) % (2**31)
    cfg = plan["config"]
    settings = {
        k: plan[k]
        for k in ("template", "weights", "bank", "comparison", "mode", "steps", "nodes", "parallel")
    }
    settings.update(
        recommendation_of=plan["id"],
        budget=budget,
        seeds=seeds,
        patience=0,
        interval=cfg["eval"]["eval_every_steps"],
        questions=cfg["eval"]["max_eval_samples"],
        ranks=list(dict.fromkeys((leader[0], challenger[0]))),
        rates=list(dict.fromkeys((leader[1], challenger[1]))),
    )
    variant_ranking = _variant_ranking(plan, _comparisons(plan))
    return dict(
        settings=settings,
        reference=params(reference),
        leader=params(leader),
        challenger=params(challenger),
        comparisons=comparisons,
        variant_ranking=variant_ranking,
        reason=reason,
        sources=sorted(contributors),
        updates=cost * pairs,
        questions=plan["questions"],
        variants=variants,
    )


def _history(supervisor, folder):
    root = supervisor.runs_root / ".experiments"
    paths = [p for p in root.glob("*/plan.json") if p.parent != folder and p.resolve() == p]
    for path in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:100]:
        record = json_file(path)
        if record and record.get("id") == path.parent.name:
            yield record


def _retry(supervisor, plan, index):
    trial = plan["trials"][_number(index, 0, len(plan["trials"]) - 1)]
    if trial["state"] not in ("interrupted", "failed"):
        raise ValueError("Retry requires a failed or interrupted trial")
    run = Path(trial["attempts"][-1]["path"])
    if _state(run)[0].get("state") in BUSY or str(run) in supervisor._children:
        raise ValueError("The original worker is still active")
    for path in supervisor.runs_root.glob(".nodes/*/*.json"):
        if (
            path.name in ("claimed.json", "pending.json")
            and json_file(path, {}).get("run") == run.name
        ):
            raise ValueError("The worker still owns this job. Check the worker first.")
    trial["state"] = "pending"


def handle(supervisor, action, body):
    if action in ("preview", "launch", "prepare"):
        plan, files = _plan(supervisor, body)
        if action == "preview":
            return {
                k: plan[k]
                for k in (
                    "signature",
                    "draws",
                    "cached",
                    "needed",
                    "bytes",
                    "updates",
                    "steps",
                    "questions",
                )
            } | {"count": len(plan["trials"])}
        if plan["missing"] and action == "launch":
            raise ValueError("Build missing rows with Cache only before launching trials")
        if plan["signature"] != body.get("signature"):
            raise ValueError("Plan changed. Preview again.")
        identifier = secrets.token_hex(8)
        folder = _directory(supervisor, identifier)
        if action == "prepare":
            if not plan["missing"]:
                raise ValueError("All selected rows already exist in the cache")
            if "local" not in plan["nodes"]:
                raise ValueError("Enable the local worker for cache production")
            cfg = RunConfig.from_dict(plan["config"])
            cfg.cache_only = True
            cfg.require_cache = False
            cfg.output_dir = str(supervisor.runs_root / ("prepare-" + identifier))
            cfg.data = str(folder / "union.jsonl")
            cfg.val_data = str(folder / "val.jsonl")
            with _LOCK:
                local = next((n for n in _workers(supervisor) if n["name"] == "local"), None)
                if not local:
                    raise ValueError("Local host busy")
                nodes.check_capacity(cfg, local)
                folder.mkdir(parents=True)
                for k in ("union.jsonl", "val.jsonl"):
                    (folder / k).write_text(files[k])
                return supervisor.start(cfg)
        folder.mkdir(parents=True)
        for k, text in files.items():
            (folder / k).write_text(text)
        plan.update(id=identifier, created=time.time(), paused=False, waiting="")
        with _LOCK:
            _save(folder, plan)
            _activate(supervisor, identifier)
        return dict(id=identifier)
    if action == "list":
        root = supervisor.runs_root / ".experiments"
        return sorted(
            [
                dict(
                    id=p.parent.name,
                    created=record["created"],
                    count=len(record["trials"]),
                    template=Path(record["template"]).name,
                )
                for p in root.glob("*/plan.json")
                if p.resolve() == p and (record := json_file(p))
            ],
            key=lambda item: item["created"],
            reverse=True,
        )
    identifier = body["id"]
    folder = _directory(supervisor, identifier)
    if action == "recommend":
        return _recommend(_read(folder), _history(supervisor, folder), body.get("budget", 256))
    with _LOCK:
        if action == "report":
            return _report(supervisor, folder)
        plan = _read(folder)
        if action == "coverage":
            trial = plan["trials"][_number(body["index"], 0, len(plan["trials"]) - 1)]
            if not trial["attempts"]:
                raise ValueError("No data consumed yet")
            run = supervisor.studio_run(trial["attempts"][-1]["path"])
            counts = Counter()
            with (run / "events.jsonl").open() as stream:
                for line in stream:
                    if line.endswith("\n"):
                        counts.update(json.loads(line).get("row_ids") or [])
            draw = trial["draw"]
            source = folder / draw
            keys = folder / (draw + ".keys")
            for path in (source, keys):
                if (
                    path.resolve().parent != folder
                    or datasets.digest(path.read_text()) != plan["files"][path.name]
                ):
                    raise ValueError("Draw file changed")
            ids = json.loads(keys.read_text())
            examples = source.read_text().split("\n")
            planned = Counter(ids)
            rows = dict(zip(ids, examples))
            return dict(
                counts=counts,
                rows=[
                    dict(key=k, planned=n, used=counts[k], example=rows[k][:180])
                    for k, n in planned.items()
                ],
            )
        if action not in ("pause", "resume", "retry", "cancel"):
            raise ValueError("Unknown experiment action")
        _refresh(supervisor, plan)
        if action == "retry":
            _retry(supervisor, plan, body["index"])
        if action == "cancel":
            for trial in plan["trials"]:
                if trial["state"] == "pending":
                    trial["state"] = "cancelled"
        plan["paused"] = action in ("pause", "cancel")
        _save(folder, plan)
        if plan["paused"]:
            getattr(supervisor, "experiment_ids", set()).discard(identifier)
        else:
            _activate(supervisor, identifier)
        return dict(id=identifier)
