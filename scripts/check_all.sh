#!/usr/bin/env bash
# Health check of every long run listed in scripts/runs.txt (run from the laptop). Runs not started yet are skipped.
#   bash scripts/check_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
grep -v '^#' scripts/runs.txt | while read -r HOST EXP; do
  [ -n "$HOST" ] || continue
  ssh -o ConnectTimeout=15 -n "$HOST" "test -f ~/runs/$EXP/lr_0.0003/log.jsonl" 2>/dev/null || continue
  echo "################ $HOST: $EXP"
  ssh -o ConnectTimeout=15 -n "$HOST" "cd ~/register_dits && source .venv/bin/activate && \
    python scripts/monitor.py ~/runs/$EXP/lr_0.0003 2>&1 | tail -n +2; \
    grep -aq RUN_FINISHED ~/runs/$EXP.console && echo '  status    FINISHED (training + evaluation)'; \
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  gpu       /'; \
    tmux ls 2>/dev/null | sed 's/^/  tmux      /'" || echo "  (unreachable)"
done
