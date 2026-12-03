#!/usr/bin/env bash
# Health check of every long run, one per Thunder instance (run from the laptop):
#   bash scripts/check_all.sh            # monitor.py on each instance + GPU use
# Instance -> experiment mapping is in RUNS below (edit if it changes).
set -uo pipefail
RUNS=(
  "tnr-0 stage1_long"
  "tnr-1 stage2_r2_long"
  "tnr-2 stage2_r4_long"
  "tnr-3 stage1_long_seed1"
)
for r in "${RUNS[@]}"; do
  set -- $r
  HOST=$1; EXP=$2
  echo "################ $HOST: $EXP"
  ssh -o ConnectTimeout=15 "$HOST" "cd ~/register_dits && source .venv/bin/activate && \
    python scripts/monitor.py ~/runs/$EXP/lr_0.0003 2>&1 | tail -n +2; \
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  gpu       /'; \
    tmux ls 2>/dev/null | sed 's/^/  tmux      /'" || echo "  (unreachable)"
done
