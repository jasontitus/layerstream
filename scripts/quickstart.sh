#!/usr/bin/env bash
# LayerStream Turnkey Bootstrap & One-Line Training Launcher (Apple Silicon Mac & Linux CUDA)
#
# Usage (from an authenticated gh/git shell):
#   gh repo clone jasontitus/layerstream && cd layerstream && ./scripts/quickstart.sh
#
# Multi-round reuse is enabled by default:
#   - Base model shards stay cached in HuggingFace Hub cache across rounds.
#   - Boundary activations (.lscache) stay cached in ./caches/<binding> (Round 2+ skips Phase 1 in 0.0s!).
#   - Optional: set PURGE_SHARDS=1 on ephemeral/distributed nodes to delete frozen prefix shards as they stream.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "==> [1/4] Checking uv & Python environment..."
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

OS_NAME="$(uname -s)"
if [ "$OS_NAME" = "Darwin" ]; then
  uv sync
else
  uv sync --extra cuda || uv sync
fi

echo "==> [2/4] Installing global Antigravity 'layerstream' skill (~/.agents/skills/layerstream)..."
mkdir -p "$HOME/.agents/skills/layerstream"
cp -R "$REPO_DIR/.agents/skills/layerstream/"* "$HOME/.agents/skills/layerstream/"

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
DATA="${DATA:-$REPO_DIR/examples/sft_sample.jsonl}"
OBJECTIVE="${OBJECTIVE:-sft}"
STEPS="${STEPS:-20}"
CACHE_DTYPE="${CACHE_DTYPE:-fp8}"
QUANT_MODE="${QUANT_MODE:-auto}"
UI_PORT="${UI_PORT:-8765}"
RUN_NAME="${RUN_NAME:-quickstart-$(date +%Y%m%d-%H%M%S)}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/runs/$RUN_NAME}"

PURGE_ARGS=()
if [ "${PURGE_SHARDS:-0}" = "1" ]; then
  PURGE_ARGS+=("--purge-prefix-shards")
fi

CACHE_ARGS=()
if [ -n "${CACHE_DIR:-}" ]; then
  CACHE_ARGS+=("--cache-dir" "$CACHE_DIR")
fi

echo "==> [3/4] Computing Hardware & Memory Fit Plan for $MODEL..."
uv run layerstream plan \
  --model "$MODEL" \
  --objective "$OBJECTIVE" \
  --quant-mode "$QUANT_MODE" \
  --cache-dtype "$CACHE_DTYPE" \
  "${PURGE_ARGS[@]+"${PURGE_ARGS[@]}"}"

echo "==> [4/4] Launching detached training worker ($OUT_DIR) + LayerStream Observatory UI (http://127.0.0.1:$UI_PORT)..."
uv run layerstream train \
  --model "$MODEL" \
  --data "$DATA" \
  --output "$OUT_DIR" \
  --objective "$OBJECTIVE" \
  --quant-mode "$QUANT_MODE" \
  --cache-dtype "$CACHE_DTYPE" \
  --steps "$STEPS" \
  "${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"}" \
  "${PURGE_ARGS[@]+"${PURGE_ARGS[@]}"}" \
  --detach

echo ""
echo "=================================================================="
echo "  Training running in background: $OUT_DIR"
echo "  Shared multi-round cache root:  $REPO_DIR/caches/"
echo "  Watch live progress in browser: http://127.0.0.1:$UI_PORT"
echo "  CLI commands:"
echo "    uv run layerstream status \"$OUT_DIR\""
echo "    uv run layerstream stop   \"$OUT_DIR\""
echo "    uv run layerstream resume \"$OUT_DIR\" --steps 100 --detach"
echo "=================================================================="
echo ""

UI_ARGS=(--workspace "$REPO_DIR" --port "$UI_PORT")
if [ "${NO_BROWSER:-0}" = "1" ]; then
  UI_ARGS+=("--no-open")
fi

exec uv run layerstream ui "${UI_ARGS[@]}"
