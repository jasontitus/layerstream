#!/usr/bin/env bash
# A small reproducible parity check. Use separate run folders and two local MLX processes.
set -euo pipefail
model=${1:-"$PWD/models/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"}
name=${2:-"ds41-$(date +%Y%m%d-%H%M%S)"}
export PYTHONPATH="$PWD/src:$PWD/../mlx-stq-trainer/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
cli=.venv/bin/layerstream
plan=(--model "$model" --target-memory-gb 24 --boundary-layer 39 --max-seq-len 128
      --lora-rank 4 --cache-dtype bf16 --quant-mode stq_175)
common=("${plan[@]}" --backend mlx --data "$PWD/examples/deepseek-python-train.jsonl"
        --val-data "$PWD/examples/deepseek-python-val.jsonl" --lora-alpha 8
        --grad-accum 2 --steps 2 --batch-size 1 --lr 0.0001)
for suffix in cache single grouped parallel parallel.rank-1; do
    if [[ -e "runs/$name-$suffix" ]]; then echo "Use a new run name" >&2; exit 1; fi
done
"$cli" plan "${plan[@]}" --est-examples 5 --avg-tokens 56
"$cli" train "${common[@]}" --cache-only --output "runs/$name-cache"
cached=("${common[@]}" --require-cache --cache-dir "$PWD/runs/$name-cache")
"$cli" train "${cached[@]}" --output "runs/$name-single"
"$cli" train "${cached[@]}" --deepseek-group-size 2 --deepseek-expert-cache-gb 4 \
    --deepseek-skip-prompt-experts --output "runs/$name-grouped"
.venv/bin/mlx.launch --backend ring -n 2 --starting-port 49764 -- .venv/bin/python -m layerstream.cli \
    train "${cached[@]}" --deepseek-rows 1,1 --output "runs/$name-parallel"
.venv/bin/python - "$name" <<'PY'
import json,sys
from pathlib import Path
from layerstream.deepseek_eval import sha

hashes=[]
for suffix in ("single","grouped","parallel","parallel.rank-1"):
    p=Path("runs")/(sys.argv[1]+"-"+suffix)
    status=json.loads((p/"status.json").read_text())
    if status["state"]!="completed" or status["step"]!=2 or not status["eval_report"]["builtin"]["reloaded"]:
        raise RuntimeError(f"{suffix} did not finish and reload")
    hashes.append(sha(p/"exported_adapters/deepseek/adapter.safetensors"))
if len(set(hashes))!=1:
    raise RuntimeError(f"Different adapter payloads {hashes}")
print("All four adapter files match",hashes[0])
PY
