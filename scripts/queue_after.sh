#!/usr/bin/env bash
# On a GPU instance: wait until the current run has finished (its console log ends with RUN_FINISHED), then start the
# next run with scripts/baseline.py. Launch it inside tmux so it survives disconnects:
#   tmux new-session -d -s next "bash scripts/queue_after.sh stage2_r4_long stage2_r6_long --config configs/stage2_r6.yaml"
# Arguments: <current experiment> <next experiment> [extra baseline.py arguments ...]
# The next run uses lr 3e-4, 50k steps, a kept checkpoint every 10k, writing to ~/runs/<next experiment>.
set -uo pipefail
cd "$(dirname "$0")/.."
CUR=$1; NEXT=$2; shift 2
until grep -aq RUN_FINISHED "$HOME/runs/$CUR.console" 2>/dev/null; do sleep 60; done
source .venv/bin/activate
python scripts/baseline.py --data "$HOME/memory_maze" --out "$HOME/runs/$NEXT" --lrs 3e-4 --steps 50000 \
  --keep-every 10000 "$@" > "$HOME/runs/$NEXT.console" 2>&1
echo RUN_FINISHED >> "$HOME/runs/$NEXT.console"
