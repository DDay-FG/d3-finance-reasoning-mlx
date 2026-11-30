#!/usr/bin/env bash
# LoRA fine-tune the base on the Opus-4.8 reasoning data.
# Usage:  BASE_MODEL=<hf-repo-or-local-path> ./scripts/train_lora.sh
#    or:  ./scripts/train_lora.sh <hf-repo-or-local-path>
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${1:-${BASE_MODEL:-mlx-community/Qwen3.6-27B-8bit}}"   # research pick (May 2026)

[ -f data/mlx/train.jsonl ] || python3 scripts/prepare_data.py

echo ">> LoRA training on: $BASE"
mlx_lm.lora --model "$BASE" --train --data data/mlx --adapter-path adapters --config config/lora.yaml

echo ">> Adapters -> ./adapters"
echo ">> Test: mlx_lm.generate --model \"$BASE\" --adapter-path adapters --prompt 'Explain the D3 data join.'"
