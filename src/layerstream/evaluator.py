"""Recorded metrics, owned scoring and explicitly selected external evaluation services."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .backends.base import StreamingBackend
from .config import RunConfig
from .data import SimpleTokenizerAdapter, TokenizedExample
from .datasets import validation_pairs
from .quant_cache import PackedBoundaryCache

_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_LOCAL_HOST_SUFFIXES = (".local", ".lan", ".internal", ".home", ".localdomain")


def _validate_endpoint_url(base_url: str, *, allow_paid_cloud: bool = False) -> None:
    """Enforce AGENTS.md Local-First Zero-Spend policy: fail closed on external/cloud URLs by default."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Server URL must be a non-empty http(s) URL")
    u = urlsplit(base_url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"Expected an http:// or https:// endpoint URL, got {base_url!r}")
    if allow_paid_cloud:
        return
    host = u.hostname.strip().lower()
    if "%" in host:
        host = host.split("%", 1)[0]
    if host in ("localhost", "ip6-localhost"):
        return
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Hostname: allow single-label LAN hosts (e.g. "m5-studio") or local mDNS/LAN suffixes.
        if "." not in host or host.endswith(_LOCAL_HOST_SUFFIXES):
            return
        raise ValueError(
            f"Refusing external/cloud endpoint {base_url!r} under Zero-Spend Local-First policy. "
            "Use a local or LAN endpoint (127.0.0.1 / private LAN) or pass --allow-paid-cloud after explicit user approval."
        ) from None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    is_local_ip = (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK)
    )
    if not is_local_ip:
        raise ValueError(
            f"Refusing public IP endpoint {base_url!r} under Zero-Spend Local-First policy. "
            "Use a local or private LAN address or pass --allow-paid-cloud after explicit user approval."
        )


def build_engine_launch_commands(
    config: RunConfig,
    export_manifest: dict[str, Any],
    port: int = 8000,
    tp_size: int = 1,
) -> dict[str, str]:
    """Generate hardened, CUDA-Graph-enabled server launch commands (`LOOP_VRAM` §2 & `REVIEW` §4/§6/§12)."""
    from .optimizations import validate_tensor_parallel_size

    validate_tensor_parallel_size(tp_size)
    if export_manifest.get("deepseek"):
        return {
            "layerstream_rescore": f"layerstream eval {shlex.quote(config.output_dir)} --engine builtin --fresh"
        }
    peft_dir = export_manifest.get("peft_dir", "<export>/peft")
    mlx_dir = export_manifest.get("mlx_adapter_dir", "<export>/mlx_adapter")
    sushi_dir = export_manifest.get("sushi_adapter_dir", "<export>/sushi_adapter")
    model = config.model
    if export_manifest.get("native_text_adapter"):
        if config.objective == "sft" and not config.train_full_suffix:
            cmds = {
                "layerstream_verify": f"layerstream verify {shlex.quote(config.output_dir)}"
            }
            if export_manifest.get("sushi_compatible"):
                cmds["sushi"] = (
                    f"sushi --serve --prefix-cache-disk off --model {shlex.quote(model)} "
                    f"--lora {shlex.quote(sushi_dir)} --port {port}"
                )
            return cmds
        return {}
    if config.quant_mode in ("stq_175", "stq_270"):
        return {}

    # Single-quoted valid JSON compilation config unlocking FULL_DECODE_ONLY CUDA Graphs without TorchDynamo breaks!
    comp_cfg = '\'{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}\''
    vllm_base = (
        f"unset PYTORCH_CUDA_ALLOC_CONF && "
        f"vllm serve {shlex.quote(model)} --tensor-parallel-size {tp_size} "
        f"--kv-cache-dtype fp8 --compilation-config {comp_cfg} --port {port}"
    )
    if config.objective == "looped_sft":
        vllm_cmd = (
            f"VLLM_LOOPED_CKPT={shlex.quote(sushi_dir)} "
            f"VLLM_LOOPED_NUM_PASSES=2 VLLM_LOOPED_CD_OMEGA=0.0 VLLM_LOOPED_CD_REF=first "
            f"{vllm_base}"
        )
    else:
        vllm_cmd = f"{vllm_base} --enable-lora --lora-modules tuned={shlex.quote(peft_dir)}"

    return {
        "mlx_server": f"mlx_lm.server --model {shlex.quote(model)} --adapter-path {shlex.quote(mlx_dir)} --port {port}",
        "vllm": vllm_cmd,
        "lm_eval": (
            f"lm_eval --model hf --model_args pretrained={shlex.quote(model)},peft={shlex.quote(peft_dir)} "
            f"--tasks {','.join(config.eval.lm_eval_tasks or ['gsm8k'])}"
        ),
    }


def _query_openai_endpoint(
    base_url: str,
    model_name: str,
    prompt: str,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout: float = 120.0,
    direct: bool = False,
    allow_paid_cloud: bool = False,
) -> dict[str, Any]:
    _validate_endpoint_url(base_url, allow_paid_cloud=allow_paid_cloud)
    url = base_url.rstrip("/")
    if url.endswith("/completions") and not url.endswith("/chat/completions"):
        raise ValueError("Use an OpenAI-compatible /v1 or /v1/chat/completions URL")
    if not url.endswith("/chat/completions") and not url.endswith("/completions"):
        url = f"{url}/chat/completions"

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if direct:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    t0 = time.perf_counter()

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read((4 << 20) + 1)
        if len(raw) > 4 << 20:
            raise ValueError("Chat response exceeded 4 MiB")
        body = json.loads(raw.decode("utf-8"))
    elapsed = max(1e-6, time.perf_counter() - t0)
    if not body.get("choices") or body.get("error"):
        raise ValueError("The server did not return a chat completion")
    choice = body["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or choice.get("text") or ""
    if not isinstance(content, str) or (not content.strip() and choice.get("finish_reason") != "length"):
        raise ValueError("The server did not return an answer as plain text")
    usage = body.get("usage") or {}
    comp_tokens = int(usage.get("completion_tokens") or max(1, len(content.split())))
    return {
        "text": content,
        "reported_model": body.get("model"),
        "completion_tokens": comp_tokens,
        "elapsed_sec": round(elapsed, 3),
        "tok_per_sec": round(comp_tokens / elapsed, 2),
        "finish_reason": choice.get("finish_reason", "unknown"),
    }


_DEFAULT_QUERY_OPENAI_ENDPOINT = _query_openai_endpoint


def _should_validate_upfront(u: Any) -> bool:
    return (
        not isinstance(u, str)
        or not u.strip()
        or "://" in u
        or _query_openai_endpoint is _DEFAULT_QUERY_OPENAI_ENDPOINT
    )


def validation_subset(
    examples: list[TokenizedExample], objective: str, limit: int
) -> list[TokenizedExample]:
    """For DPO one validation sample is an ordered preference, not one continuation."""
    if objective != "dpo":
        return examples[:limit]
    if limit < 1:
        raise ValueError("DPO validation requires a positive pair limit")
    subset = []
    for chosen, rejected, _ in validation_pairs(examples):
        if len(subset) < 2 * limit:
            subset.extend((chosen, rejected))
    return subset


def run_builtin_evaluation(
    backend: StreamingBackend,
    tokenizer: SimpleTokenizerAdapter,
    val_examples: list[TokenizedExample],
    cache: PackedBoundaryCache,
    config: RunConfig,
    *,
    include_generations: bool = True,
    cached_stock_t1: dict[str, Any] | None = None,
    cached_final_sft: dict[str, Any] | None = None,
    cached_final_depths: dict[str, Any] | None = None,
    on_generation=None,
) -> dict[str, Any]:
    """Run paired Base vs. Adapter NLL/Perplexity (using shared-pass `evaluate_multi_depth_nll` + `stock_t1_cache`)."""
    eval_subset = validation_subset(val_examples, config.objective, max(1, config.eval.max_eval_samples))
    depth_sweep: dict[str, Any] = {}
    state_gain_t2: float | None = None

    if config.objective == "looped_sft":
        depths = sorted(set([1] + [int(d) for d in config.eval.loop_eval_depths]))
        multi = cached_final_depths or backend.evaluate_multi_depth_nll(
            eval_subset,
            cache,
            depths,
            chunk_tokens=config.ce_chunk_tokens,
            cached_stock_t1=cached_stock_t1,
        )
        by_d = multi["by_depth"]
        base_nll = by_d["1"]
        primary_d = str(max(depths))
        tuned_nll = by_d[primary_d]
        depth_sweep = {f"T={k}": v for k, v in by_d.items()}
        if multi.get("anchor_only_t2") is not None:
            depth_sweep["anchor_only_T=2"] = {"nll": multi["anchor_only_t2"]}
            state_gain_t2 = multi.get("state_gain_t2")
    else:
        base_nll = cached_stock_t1 or backend.evaluate_nll(
            eval_subset,
            cache,
            chunk_tokens=config.ce_chunk_tokens,
            adapter_enabled=False,
            loop_depth=1,
        )
        tuned_nll = cached_final_sft or backend.evaluate_nll(
            eval_subset, cache, chunk_tokens=config.ce_chunk_tokens, adapter_enabled=True
        )

    nll_delta = round(tuned_nll["nll"] - base_nll["nll"], 6)
    rel_improvement_pct = (
        round((base_nll["nll"] - tuned_nll["nll"]) / max(1e-8, base_nll["nll"]) * 100.0, 2)
        if base_nll["nll"] > 0
        else 0.0
    )

    comparisons: list[dict[str, Any]] = []
    generations_skipped_reason: str | None = None
    has_prefix = True
    if hasattr(backend, "streamer") and hasattr(backend, "boundary_layer"):
        has_prefix = backend.streamer.has_local_prefix_shards(int(backend.boundary_layer))
    from .generation import Session, prompt_ids, supports

    generation = None
    cached_samples = (
        config.eval.compare_generations
        and has_prefix
        and supports(backend, config)
        and not config.eval.compare_prompts
        and all(ex.prompt_text.strip() for ex in eval_subset[:2])
    )
    if include_generations and (config.eval.generate_bank or cached_samples):
        if not supports(backend, config):
            raise ValueError(
                "Direct question bank generation requires Qwen4, Inkling 2 Mini, Qwen2 or Llama MLX LoRA SFT"
            )
        session = Session(backend, config, tokenizer, on_generation or (lambda **kw: None))
        selected = eval_subset if config.eval.generate_bank else eval_subset[:2]
        prompts = [prompt_ids(ex, tokenizer, direct=config.eval.generate_bank) for ex in selected]
        limit = min(128 if config.eval.generate_bank else 64, config.eval.max_new_tokens)
        adapter = Path(config.output_dir) / "exported_adapters/mlx_adapter/adapters.safetensors"
        with adapter.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        started = time.perf_counter()
        base = session.generate(prompts, None, limit)
        switched = time.perf_counter()
        tuned = session.generate(prompts, sha, limit)
        session.stats["seconds"] = dict(
            base=round(switched - started, 6),
            final=round(time.perf_counter() - switched, 6),
        )
        generation = session.stats
        for ex, a, b in zip(selected, base, tuned, strict=True):
            comparisons.append(
                dict(
                    prompt=ex.prompt_text,
                    expected=ex.response_text,
                    base_output=tokenizer.decode(a),
                    adapter_output=tokenizer.decode(b),
                    base_tokens=len(a),
                    adapter_tokens=len(b),
                    token_delta=len(b) - len(a),
                    base_truncated=not a or a[-1] not in session.stop,
                    adapter_truncated=not b or b[-1] not in session.stop,
                    adapter_reached_eos=bool(b and b[-1] in session.stop),
                )
            )
    elif include_generations and config.eval.compare_generations and not has_prefix:
        generations_skipped_reason = "prefix_shards_purged"
    elif include_generations and config.eval.compare_generations:
        prompts = list(config.eval.compare_prompts)
        if not prompts and eval_subset:
            prompts = [ex.prompt_text for ex in eval_subset[:2] if ex.prompt_text.strip()]
        if not prompts:
            prompts = ["Summarize what you learned:"]

        max_gen = min(64, config.eval.max_new_tokens)
        for p_text in prompts[:3]:
            p_ids = tokenizer.encode(p_text)
            if tokenizer.bos_token_id is not None and (
                not p_ids or p_ids[0] != tokenizer.bos_token_id
            ):
                p_ids = [tokenizer.bos_token_id] + p_ids
            base_ids = backend.generate_text(
                p_ids,
                max_new_tokens=max_gen,
                temperature=config.eval.temperature,
                adapter_enabled=False,
            )
            tuned_ids = backend.generate_text(
                p_ids,
                max_new_tokens=max_gen,
                temperature=config.eval.temperature,
                adapter_enabled=True,
            )
            comparisons.append(
                {
                    "prompt": p_text,
                    "base_output": tokenizer.decode(base_ids),
                    "adapter_output": tokenizer.decode(tuned_ids),
                    "base_tokens": len(base_ids),
                    "adapter_tokens": len(tuned_ids),
                    "token_delta": len(tuned_ids) - len(base_ids),
                    "adapter_reached_eos": bool(
                        tuned_ids
                        and (
                            tuned_ids[-1] == tokenizer.eos_token_id
                            or len(tuned_ids) < max_gen
                        )
                    ),
                }
            )

    return {
        "engine": "builtin",
        "num_evaluated": len(eval_subset),
        "base": base_nll,
        "adapter": tuned_nll,
        "nll_delta": nll_delta,
        "improvement_pct": rel_improvement_pct,
        "improved": tuned_nll["nll"] < base_nll["nll"],
        "state_gain_t2": state_gain_t2,
        "depth_sweep": depth_sweep or None,
        **({"generation": generation} if generation else {}),
        "comparisons": comparisons,
        "generations_skipped_reason": generations_skipped_reason,
    }


HTTP_ENGINES = (
    "sushi",
    "vllm",
    "llamacpp",
    "openai_http",
    "mlx-serve",
    "mlx_lm",
    "ollama",
    "lmstudio",
)


def generation_questions(path):
    """Read explicit user prompts only. Never send held-out answers to a runner."""
    if not path:
        return []
    path = Path(path).expanduser()
    if path.stat().st_size > 8 << 20:
        raise ValueError("Use a JSONL bank under 8 MiB")
    questions = []
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            prompt = r.get("prompt")
            answer = r.get("answer", r.get("completion"))
            if (
                not isinstance(prompt, str)
                or not prompt.strip()
                or (answer is not None and not isinstance(answer, str))
            ):
                raise ValueError(
                    "Each JSONL row needs a prompt string and optional answer or completion string"
                )
            questions.append((prompt, answer))
    if not questions:
        raise ValueError("Empty generation bank")
    return questions


def _grade_http_answer(output_text: str, finish_reason: str, reference: str, score_mode: str) -> bool:
    if finish_reason != "stop":
        return False
    if score_mode == "regex":
        return bool(re.search(reference, output_text.strip()))
    from .search import build_normalizer

    norm = build_normalizer(score_mode)
    ref_norm = norm(reference)
    if ref_norm is None:
        raise ValueError(f"Invalid {score_mode} reference {reference!r}")
    return norm(output_text) == ref_norm


def _parallel_answers(
    urls, model, prompts, *, tokens, temperature, timeout, direct, allow_paid_cloud=False
):
    """One question in flight per replica. Faster replicas draw more work."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    if not 1 <= len(urls) <= 32 or len(set(urls)) != len(urls):
        raise ValueError("Choose 1–32 distinct model servers")
    if not 1 <= timeout <= 86400:
        raise ValueError("Set the request timeout between 1 and 86400 seconds")
    for u in urls:
        if _should_validate_upfront(u):
            _validate_endpoint_url(u, allow_paid_cloud=allow_paid_cloud)
    remaining = iter(enumerate(prompts))
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        pending = {}

        def assign(url):
            pair = next(remaining, None)
            if pair is None:
                return
            i, prompt = pair
            extra_kw = (
                {"allow_paid_cloud": allow_paid_cloud}
                if (_query_openai_endpoint is _DEFAULT_QUERY_OPENAI_ENDPOINT or allow_paid_cloud)
                else {}
            )
            task = pool.submit(
                _query_openai_endpoint,
                url,
                model,
                prompt,
                max_tokens=tokens,
                temperature=temperature,
                timeout=timeout,
                direct=direct,
                **extra_kw,
            )
            pending[task] = (url, i)

        for url in urls:
            assign(url)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for task in done:
                url, i = pending.pop(task)
                answer = task.result()
                if len(urls) > 1 and answer["reported_model"] != model:
                    raise ValueError(
                        "Replica reported a different model ID. Check the served model and adapter."
                    )
                yield i, url, answer
                assign(url)


def run_external_engine_evaluation(
    config: RunConfig,
    export_manifest: dict[str, Any],
    output_dir: Path,
    val_examples: list[TokenizedExample] | None = None,
    *,
    replicas=(),
    timeout=120,
    direct=False,
    on_answer=None,
    limit: int | None = None,
    score: str = "exact",
    allow_paid_cloud: bool = False,
) -> dict[str, Any]:
    """Call an already running server, harness, or configured command."""
    engine = config.eval.engine
    launch_cmds = build_engine_launch_commands(config, export_manifest)
    eval_out = output_dir / "external_eval"
    eval_out.mkdir(parents=True, exist_ok=True)

    if engine in HTTP_ENGINES:
        server_url = config.eval.server_url or "http://127.0.0.1:8000/v1"
        urls = [server_url, *replicas]
        for u in urls:
            if _should_validate_upfront(u):
                _validate_endpoint_url(u, allow_paid_cloud=allow_paid_cloud)
        model_id = config.eval.server_model or ("tuned" if engine == "vllm" else "")
        if not model_id.strip():
            raise ValueError("Set the served model ID or alias from /v1/models")
        if limit is not None and not 1 <= int(limit) <= 10000:
            raise ValueError("--limit must be from 1 to 10000")
        questions = generation_questions(config.eval.prompt_file)
        if questions and score != "exact":
            from .search import validate_references

            validate_references(
                score, [], [{"completion": ans} for _, ans in questions if ans is not None]
            )
        prompts = [q[0] for q in questions] or list(config.eval.compare_prompts)
        if not prompts and val_examples:
            prompts = [ex.prompt_text for ex in val_examples[:4] if ex.prompt_text.strip()]
        if not prompts:
            raise ValueError(
                "Supply a JSONL question bank with --prompts or configure eval.compare_prompts"
            )

        # When --prompts is supplied, evaluate the full bank unless --limit is explicitly set.
        cap = (
            int(limit)
            if limit is not None
            else (len(prompts) if questions else max(1, config.eval.max_eval_samples))
        )
        results: list[dict[str, Any]] = []
        per_item_log = eval_out / "results.jsonl"
        try:
            with per_item_log.open("w", encoding="utf-8") as rlog:
                selected = prompts[: max(1, cap)]
                for idx, url, tuned_resp in _parallel_answers(
                    urls,
                    model_id,
                    selected,
                    tokens=config.eval.max_new_tokens,
                    temperature=config.eval.temperature,
                    timeout=timeout,
                    direct=direct,
                    allow_paid_cloud=allow_paid_cloud,
                ):
                    p_text = selected[idx]
                    item = {
                        "index": idx,
                        "worker": url,
                        "prompt": p_text,
                        "max_tokens": config.eval.max_new_tokens,
                        "response": tuned_resp,
                    }
                    if questions and questions[idx][1] is not None:
                        item["exact"] = _grade_http_answer(
                            tuned_resp["text"],
                            tuned_resp["finish_reason"],
                            questions[idx][1],
                            score,
                        )
                    results.append(item)
                    rlog.write(json.dumps(item) + "\n")
                    rlog.flush()
                    if on_answer:
                        on_answer(item, len(results), len(selected))
            results.sort(key=lambda row: row["index"])
            mean_tps = round(
                sum(r["response"]["tok_per_sec"] for r in results) / max(1, len(results)), 2
            )
            return {
                "engine": engine,
                "status": "completed",
                "server_url": server_url,
                "requested_model": model_id,
                "binding_verified": False,
                "direct_requested": direct,
                "score_mode": score,
                "bank_digest": hashlib.sha256(
                    json.dumps(
                        (questions or [(p, None) for p in prompts])[: len(results)],
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
                "temperature": config.eval.temperature,
                "max_new_tokens": config.eval.max_new_tokens,
                "graded": sum("exact" in r for r in results),
                "exact": sum(bool(r.get("exact")) for r in results),
                "results_jsonl": str(per_item_log),
                "num_evaluated": len(results),
                "mean_tok_per_sec": mean_tps,
                "samples": results,
                "launch_commands": launch_cmds,
            }
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {
                "engine": engine,
                "status": "endpoint_unreachable",
                "server_url": server_url,
                "message": (
                    f"Could not connect to {engine} server at {server_url} ({exc}). "
                    f"Check the running server URL and re-run `layerstream eval`."
                ),
                "recommended_launch": launch_cmds.get(engine),
                "launch_commands": launch_cmds,
            }

    if engine == "lm_eval":
        tasks = ",".join(config.eval.lm_eval_tasks or ["gsm8k"])
        peft_dir = export_manifest["peft_dir"]
        cmd = [
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={config.model},peft={peft_dir}",
            "--tasks",
            tasks,
            "--output_path",
            str(eval_out),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            return {
                "engine": "lm_eval",
                "status": "completed" if proc.returncode == 0 else "failed",
                "exit_code": proc.returncode,
                "tasks": tasks,
                "stdout_tail": proc.stdout[-4000:],
                "stderr_tail": proc.stderr[-2000:],
                "output_dir": str(eval_out),
            }
        except FileNotFoundError:
            return {
                "engine": "lm_eval",
                "status": "not_installed",
                "message": "Install EleutherAI lm-evaluation-harness (`uv pip install lm-eval`) to run lm_eval tasks.",
                "recommended_command": launch_cmds.get("lm_eval"),
            }

    if engine == "custom_cmd":
        if not config.eval.custom_command:
            raise ValueError("eval.engine='custom_cmd' requires eval.custom_command template")
        # Safe literal token substitution so shell JSON braces (e.g. --compilation-config '{"mode":0}') never raise KeyError!
        replacements = {
            "{model}": str(config.model),
            "{adapter}": str(export_manifest.get("peft_dir", "")),
            "{peft_dir}": str(export_manifest.get("peft_dir", "")),
            "{mlx_dir}": str(export_manifest.get("mlx_adapter_dir", "")),
            "{sushi_dir}": str(export_manifest.get("sushi_adapter_dir", "")),
            "{project}": str(output_dir),
            "{out}": str(eval_out),
        }
        formatted = config.eval.custom_command
        for token_k, token_v in replacements.items():
            formatted = formatted.replace(token_k, token_v)
        if "{{" in formatted and "}}" in formatted:
            formatted = formatted.replace("{{", "{").replace("}}", "}")
        proc = subprocess.run(formatted, shell=True, capture_output=True, text=True, timeout=7200)
        parsed_scorecard = None
        for cand in ("scorecard.json", "summary.json", "results.json"):
            if (eval_out / cand).is_file():
                try:
                    parsed_scorecard = json.loads((eval_out / cand).read_text())
                    break
                except Exception:
                    pass
        return {
            "engine": "custom_cmd",
            "status": "completed" if proc.returncode == 0 else "failed",
            "command": formatted,
            "exit_code": proc.returncode,
            "scorecard": parsed_scorecard,
            "stdout_tail": proc.stdout[-4000:],
            "stderr_tail": proc.stderr[-2000:],
        }

    raise ValueError(f"Unsupported evaluation engine: {engine!r}")
