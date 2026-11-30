#!/usr/bin/env bash
# Post-reboot prep + launch for the distill-tutor LoRA run.
# Run as your NORMAL user (it prompts for sudo where needed). Do NOT prefix with `sudo`.
#   cd ~/Projects/d3-observable-lab/distill-tutor && ./scripts/pre-train.sh
set -uo pipefail
cd "$(dirname "$0")/.."

echo ">> 1/3  GPU wired-mem cap -> 100 GB  (resets every reboot; rollback: sudo sysctl iogpu.wired_limit_mb=0)"
sudo sysctl iogpu.wired_limit_mb=102400 || echo "   WARN: cap not set; training will use the ~96 GB default (still OK for the 4-layer run)"

echo ">> 2/3  quiescing background contention (Ollama / cloud sync / Spotlight) -- the panic cause"
launchctl bootout "gui/$(id -u)/com.ollama.ollama" 2>/dev/null || true
for app in "Microsoft Teams" "OneDrive" "Dropbox"; do
  osascript -e "tell application \"$app\" to quit" 2>/dev/null || true
done
sudo mdutil -i off / >/dev/null 2>&1 || echo "   WARN: could not pause Spotlight indexing"

echo ">> 3/3  launching LoRA (4 layers / batch 2 / seq 2048), detached -> /tmp/train.log"
MTL_SHADER_VALIDATION=0 MLX_METAL_DEBUG=0 \
  nohup caffeinate -dimsu nice -n 5 \
  mlx_lm.lora --model mlx-community/Qwen3.6-27B-8bit --train \
    --data data/mlx --adapter-path adapters --config config/lora.yaml \
  > /tmp/train.log 2>&1 &

echo ">> launched (pid $!).  Watch:  tail -f /tmp/train.log"
echo ">> SUCCESS looks like: 'Iter 20: Train loss .. Peak mem ~68-80 GB', val loss falling from ~1.75,"
echo "   and adapters/adapters.safetensors appearing at iter 25 (save_every=25)."
echo ">> If it OOMs again on THIS config after a clean reboot, it is a version regression, not"
echo "   system state -- investigate mlx/mlx_lm versions; do NOT raise the cap (re-triggers the panic)."
