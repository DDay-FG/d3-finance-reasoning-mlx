#!/usr/bin/env bash
# Fuse LoRA adapters into the base, then quantize to MLX 8-bit.
# Usage:
#   BASE_MODEL=<repo-or-path> ./scripts/fuse.sh
#   ADAPTER_PATH=adapters_v2_clean FUSED_PATH=fused-v2-clean-fp16 OUT_MODEL=qwen3.6-v2-clean-8bit ./scripts/fuse.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${1:-${BASE_MODEL:-mlx-community/Qwen3.6-27B-8bit}}"   # same base used for training
ADAPTER_PATH="${ADAPTER_PATH:-adapters}"
FUSED_PATH="${FUSED_PATH:-fused-fp16}"
OUT_MODEL="${OUT_MODEL:-qwen3.6-opus48-d3-mlx-8bit}"
Q_BITS="${Q_BITS:-8}"

[ -d "$ADAPTER_PATH" ] || { echo "No ./$ADAPTER_PATH — run training first or set ADAPTER_PATH."; exit 1; }

echo ">> Fusing $ADAPTER_PATH -> $FUSED_PATH"
mlx_lm.fuse --model "$BASE" --adapter-path "$ADAPTER_PATH" --save-path "$FUSED_PATH"

echo ">> Quantizing -> $OUT_MODEL (${Q_BITS}-bit)"
mlx_lm.convert --hf-path "$FUSED_PATH" --mlx-path "$OUT_MODEL" -q --q-bits "$Q_BITS"

echo ">> Final model: ./$OUT_MODEL"
echo ">> Serve with: MODEL=$OUT_MODEL ./scripts/serve.sh"
