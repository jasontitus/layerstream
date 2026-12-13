#!/usr/bin/env bash
# Controlled preference test. All data are synthetic, with no LiveCodeBench questions.
set -euo pipefail
model=${1:-"$PWD/models/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"}
name=${2:-"ds-pref-$(date +%Y%m%d-%H%M%S)"}
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo "Use a simple run name" >&2; exit 1; }
export PYTHONPATH="$PWD/src:$PWD/../mlx-stq-trainer/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
lab="$PWD/runs/$name-data"
for suffix in data go mix1 mix2 mix3 java; do
    if [[ -e "runs/$name-$suffix" ]]; then echo "Use a new run name" >&2; exit 1; fi
done
.venv/bin/python - "$lab" <<'PY'
import json, sys
from pathlib import Path
lab = Path(sys.argv[1])
lab.mkdir(parents=True)
for split, projects in (
    ("train", ["a URL shortener", "a log collector", "a billing web service", "a message queue consumer"]),
    ("val", ["an image resizing service", "a background scheduler", "a database proxy", "a metrics exporter"]),
):
    for language in ("Go", "Java"):
        with (lab / f"{language.lower()}-{split}.jsonl").open("x") as out:
            for i, project in enumerate(projects):
                order = "Java or Go" if i % 2 else "Go or Java"
                question = f"Which language should our team use to build {project}? Reply with one word, {order}."
                print(json.dumps(dict(prompt=question, completion=language, source_id=project.split(" ",1)[1])), file=out)
go, java = [(lab / f"{lang}-train.jsonl").read_text().splitlines() for lang in ("go", "java")]
for n in range(1, 4):
    (lab / f"mix{n}-train.jsonl").write_text("\n".join(java[:n] + go[n:]) + "\n")
PY
common=(--model "$model" --backend mlx --boundary-layer 39 --target-memory-gb 24
    --max-seq-len 64 --lora-rank 4 --lora-alpha 8 --cache-dtype bf16 --quant-mode stq_175
    --batch-size 1 --grad-accum 4 --deepseek-group-size 8)
for lang in go java; do
    .venv/bin/layerstream train "${common[@]}" --data "$lab/$lang-train.jsonl" --val-data "$lab/$lang-val.jsonl" \
        --deepseek-expert-cache-gb 0 --cache-only --steps 1 --output "$lab/pool/$lang"
done
runs=()
for lang in go mix1 mix2 mix3 java; do
    val=java
    if [[ "$lang" == go ]]; then val=go; fi
    .venv/bin/layerstream train "${common[@]}" --data "$lab/$lang-train.jsonl" --val-data "$lab/$val-val.jsonl" \
        --deepseek-expert-cache-gb 4 --deepseek-skip-prompt-experts --require-cache --cache-dir "$lab/pool" \
        --steps 10 --lr 0.002 --output "runs/$name-$lang"
    runs+=("runs/$name-$lang")
done
.venv/bin/python -m layerstream.deepseek_preview "${runs[@]}" \
    --repeat 3 --expert-cache-gb 4 --skip-prompt-experts | tee "$lab/preview.jsonl"
