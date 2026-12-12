"""Pluggable Multi-Engine Evaluation Drivers for LayerStream.

Supports 7 evaluation targets from one unified `run_evaluation()` entry point:
1. `builtin`     : Fast pre-cached held-out NLL/perplexity (+ multi-depth T=1,2,3 loop state gain)
                   and layer-streamed side-by-side Base vs. Adapter generation comparison.
2. `sushi`       : Apple Silicon `sushi` / `mlx-serve` STQ 1.75bpw/2.7bpw & Looped sidecar engine.
3. `vllm`        : NVIDIA CUDA `vLLM` (`MXFP4`/`FP8` + `--enable-lora` or `dsv41_loop` CUDA Graphs).
4. `llamacpp`    : `llama-server` for `GSQ-RCO` GGUF and `EXL3` / K-quant checkpoints with `--lora`.
5. `openai_http` : Any local or remote OpenAI-compatible `/v1` server (`SGLang`, `LM Studio`, `Ollama`).
6. `lm_eval`     : EleutherAI `lm-evaluation-harness` (`lm_eval --model hf --model_args peft=...`).
7. `custom_cmd`  : Arbitrary benchmark script template (`lcb_eval.py`, `agentic_tool_eval.py`, etc.).
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .backends.base import StreamingBackend
from .config import RunConfig
from .data import SimpleTokenizerAdapter, TokenizedExample
from .quant_cache import PackedBoundaryCache


def build_engine_launch_commands(
    config: RunConfig,
    export_manifest: dict[str, Any],
    port: int = 8000,
    tp_size: int = 1,
) -> dict[str, str]:
    """Generate hardened, CUDA-Graph-enabled server launch commands (`LOOP_VRAM` §2 & `REVIEW` §4/§6/§12)."""
    from .optimizations import validate_tensor_parallel_size

    validate_tensor_parallel_size(tp_size)
    peft_dir = export_manifest.get("peft_dir", "<export>/peft")
    mlx_dir = export_manifest.get("mlx_adapter_dir", "<export>/mlx_adapter")
    sushi_dir = export_manifest.get("sushi_adapter_dir", "<export>/sushi_adapter")
    model = config.model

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

    # Fail-closed TP weight-binding verification snippet (`REVIEW` §4.5 & §6.3)
    vllm_bind_verify = (
        f'bound_cnt=$(grep -c "bound weights\\|lora" vllm_server.log || true); '
        f'[ "${{bound_cnt:-0}}" -ge {tp_size} ] || {{ echo "ERROR: adapter failed to bind on all {tp_size} TP ranks"; exit 1; }}'
    )

    return {
        "sushi": (
            f"sushi serve --model {shlex.quote(model)} --adapter {shlex.quote(sushi_dir)} "
            f"--loop-cd-omega 0.0 --loop-cd-ref first --port {port}"
        ),
        "mlx_server": f"mlx_lm.server --model {shlex.quote(model)} --adapter-path {shlex.quote(mlx_dir)} --port {port}",
        "vllm": vllm_cmd,
        "vllm_verify_bind": vllm_bind_verify,
        "llamacpp": (
            f"llama-server -m {shlex.quote(model)} --lora {shlex.quote(peft_dir + '/adapter_model.safetensors')} "
            f"--port {port}"
        ),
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
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions") and not url.endswith("/completions"):
        url = f"{url}/chat/completions"

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = max(1e-6, time.perf_counter() - t0)
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or choice.get("text") or ""
    usage = body.get("usage") or {}
    comp_tokens = int(usage.get("completion_tokens") or max(1, len(content.split())))
    return {
        "text": content,
        "completion_tokens": comp_tokens,
        "elapsed_sec": round(elapsed, 3),
        "tok_per_sec": round(comp_tokens / elapsed, 2),
        "finish_reason": choice.get("finish_reason", "unknown"),
    }


def run_builtin_evaluation(
    backend: StreamingBackend,
    tokenizer: SimpleTokenizerAdapter,
    val_examples: list[TokenizedExample],
    cache: PackedBoundaryCache,
    config: RunConfig,
    *,
    include_generations: bool = True,
    cached_stock_t1: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run paired Base vs. Adapter NLL/Perplexity (using shared-pass `evaluate_multi_depth_nll` + `stock_t1_cache`)."""
    eval_subset = val_examples[: max(1, config.eval.max_eval_samples)]
    depth_sweep: dict[str, Any] = {}
    state_gain_t2: float | None = None

    if config.objective == "looped_sft":
        depths = sorted(set([1] + [int(d) for d in config.eval.loop_eval_depths]))
        multi = backend.evaluate_multi_depth_nll(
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
            eval_subset, cache, chunk_tokens=config.ce_chunk_tokens, adapter_enabled=False, loop_depth=1
        )
        tuned_nll = backend.evaluate_nll(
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
    if include_generations and config.eval.compare_generations and not has_prefix:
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
            if tokenizer.bos_token_id is not None and (not p_ids or p_ids[0] != tokenizer.bos_token_id):
                p_ids = [tokenizer.bos_token_id] + p_ids
            base_ids = backend.generate_text(
                p_ids, max_new_tokens=max_gen, temperature=config.eval.temperature, adapter_enabled=False
            )
            tuned_ids = backend.generate_text(
                p_ids, max_new_tokens=max_gen, temperature=config.eval.temperature, adapter_enabled=True
            )
            comparisons.append(
                {
                    "prompt": p_text,
                    "base_output": tokenizer.decode(base_ids),
                    "adapter_output": tokenizer.decode(tuned_ids),
                    "base_tokens": len(base_ids),
                    "adapter_tokens": len(tuned_ids),
                    "token_delta": len(tuned_ids) - len(base_ids),
                    "adapter_reached_eos": bool(tuned_ids and tuned_ids[-1] == tokenizer.eos_token_id),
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
        "comparisons": comparisons,
        "generations_skipped_reason": generations_skipped_reason,
    }


def run_external_engine_evaluation(
    config: RunConfig,
    export_manifest: dict[str, Any],
    output_dir: Path,
    val_examples: list[TokenizedExample] | None = None,
) -> dict[str, Any]:
    """Execute evaluation against `sushi`, `vllm`, `llamacpp`, `openai_http`, `lm_eval`, or `custom_cmd`."""
    engine = config.eval.engine
    launch_cmds = build_engine_launch_commands(config, export_manifest)
    eval_out = output_dir / "external_eval"
    eval_out.mkdir(parents=True, exist_ok=True)

    if engine in ("sushi", "vllm", "llamacpp", "openai_http"):
        server_url = config.eval.server_url or "http://127.0.0.1:8000/v1"
        prompts = list(config.eval.compare_prompts)
        if not prompts and val_examples:
            prompts = [ex.prompt_text for ex in val_examples[:4] if ex.prompt_text.strip()]
        if not prompts:
            prompts = ["Write a concise Python binary search implementation."]

        results: list[dict[str, Any]] = []
        per_item_log = eval_out / "results.jsonl"
        try:
            with per_item_log.open("w", encoding="utf-8") as rlog:
                for idx, p_text in enumerate(prompts[: max(1, config.eval.max_eval_samples)]):
                    tuned_resp = _query_openai_endpoint(
                        server_url,
                        "tuned",
                        p_text,
                        max_tokens=config.eval.max_new_tokens,
                        temperature=config.eval.temperature,
                    )
                    item = {"index": idx, "prompt": p_text, "max_tokens": config.eval.max_new_tokens, "response": tuned_resp}
                    results.append(item)
                    rlog.write(json.dumps(item) + "\n")
            mean_tps = round(
                sum(r["response"]["tok_per_sec"] for r in results) / max(1, len(results)), 2
            )
            return {
                "engine": engine,
                "status": "completed",
                "server_url": server_url,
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
                    f"Start the serving engine with the provided launch command and re-run `layerstream eval`."
                ),
                "recommended_launch": launch_cmds.get(engine, launch_cmds["vllm"]),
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
                "recommended_command": launch_cmds["lm_eval"],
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
