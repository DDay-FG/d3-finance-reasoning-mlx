#!/usr/bin/env bash
# Full metered generation: finance reasoning (pillar 1+2) + chart-selection reasoning (pillar 3).
# env -u strips any empty ANTHROPIC_API_KEY override so varlock resolves the real key from .env.local.
set -e
cd "$(dirname "$0")/.."
KEYVAR="ANTHROPIC_API_KEY"

echo "=== PILLAR 1+2: finance reasoning (gen_dataset --n 400) @ $(date +%T) ==="
env -u "$KEYVAR" varlock run -- .venv/bin/python scripts/gen_dataset.py --n 400 --per-call 3

echo "=== PILLAR 3: chart-selection reasoning (--per-chart 2 --finance) @ $(date +%T) ==="
env -u "$KEYVAR" varlock run -- .venv/bin/python scripts/charts_to_reasoning.py --per-chart 2 --finance

echo "=== ALL GENERATION DONE @ $(date +%T) ==="
.venv/bin/python -c "import json;r=[json.loads(l) for l in open('cost_ledger.jsonl') if l.strip()];print(f'FINAL spend: \${sum(x[\"cost_usd\"] for x in r):.4f} over {len(r)} calls')"
