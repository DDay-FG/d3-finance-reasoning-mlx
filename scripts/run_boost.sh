#!/usr/bin/env bash
# Finance-plurality booster — runs ONLY after the chart-reasoning job exits (shared ledger:
# never concurrent, or the two hard-caps race). Self-stops at --hard-cap $52
# (~$20 of booster headroom after charts consume ~$32 → ~800 finance examples → finance plurality).
set -e
cd "$(dirname "$0")/.."
KEYVAR="ANTHROPIC_API_KEY"

echo "=== waiting for chart-reasoning job to finish @ $(date +%T) ==="
while pgrep -f charts_to_reasoning >/dev/null 2>&1; do sleep 20; done
echo "=== chart job done; starting finance booster @ $(date +%T) ==="

env -u "$KEYVAR" varlock run -- .venv/bin/python scripts/gen_dataset.py \
  --n 800 --per-call 3 --boost --hard-cap 52 --out data/generated_boost.jsonl

echo "=== BOOSTER DONE @ $(date +%T) ==="
.venv/bin/python -c "import json;r=[json.loads(l) for l in open('cost_ledger.jsonl') if l.strip()];print(f'FINAL spend: \${sum(x[\"cost_usd\"] for x in r):.4f} over {len(r)} calls')"
