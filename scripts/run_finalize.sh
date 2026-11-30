#!/usr/bin/env bash
# Auto-package the FINAL dataset once ALL generation has completed.
# Waits for charts + booster + any gen to exit, then snapshots a versioned release.
set -e
cd "$(dirname "$0")/.."

echo "=== finalize: waiting for all generation to finish @ $(date +%T) ==="
while pgrep -f 'charts_to_reasoning.py|gen_dataset.py|run_boost.sh|run_fullgen.sh' >/dev/null 2>&1; do
  sleep 20
done
sleep 8   # settle: ensure final per-example flush completed

echo "=== all generation done; packaging release @ $(date +%T) ==="
.venv/bin/python scripts/prepare_data.py          # refresh data/mlx for training
.venv/bin/python scripts/package_dataset.py --version v1.0.0

echo "=== FINALIZE DONE @ $(date +%T) ==="
