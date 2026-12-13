#!/usr/bin/env bash
# Run from the repository root with the LayerStream virtual environment installed.
set -euo pipefail

model=${1:-"$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"}
budget=${2:-24}
out=${3:-"runs/qwen4-${budget}gb-$(date +%Y%m%d-%H%M%S)"}
cli=${LAYERSTREAM_CLI:-.venv/bin/layerstream}
if [[ ! -f "$model/config.json" || ! -f "$model/model.safetensors.index.json" ]]; then
    echo "Expected the local Qwen4 Sushi STQ pack in $model" >&2
    exit 1
fi
if [[ -e "$out" ]]; then
    echo "Choose a new output directory for a cold run ($out already exists)" >&2
    exit 1
fi

boundary=38
length=128
if ((budget <= 12)); then boundary=39; length=80; fi
common=(--model "$model" --target-memory-gb "$budget" --boundary-layer "$boundary"
        --max-seq-len "$length" --lora-rank 4 --cache-dtype bf16)
"$cli" plan "${common[@]}" --est-examples 4 --avg-tokens 49
"$cli" train "${common[@]}" --backend mlx --data examples/sft_sample.jsonl \
    --output "$out" --cache-dir "$out/boundaries" --lora-alpha 8 --grad-accum 1 \
    --steps 10 --ce-chunk-tokens 32 --stem-ram-gb 0
"$cli" verify "$out"
