#!/usr/bin/env bash
# Serve the distilled model (OpenAI-compatible API) or chat in the terminal.
# Usage:  ./scripts/serve.sh        # server on :8080
#         ./scripts/serve.sh chat   # interactive REPL
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-qwen3.6-opus48-d3-mlx-8bit}"

if [ "${1:-serve}" = "chat" ]; then
  exec mlx_lm.chat --model "$MODEL"
fi

echo ">> OpenAI-compatible server at http://127.0.0.1:8080/v1"
echo ">> Point any client (Open WebUI, Cursor, curl) at that base URL."
exec mlx_lm.server --model "$MODEL" --port 8080
