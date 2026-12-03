#!/usr/bin/env bash
# Health check of every long run listed in scripts/runs.txt (run from the laptop). Runs not started yet are skipped.
#   bash scripts/check_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
# runs.txt lines: <host> <exp> [<tag>]; a tagged line (e.g. "decay") is a later phase of the same run directory with
# its own console ~/runs/<exp>_<tag>.console. Each run directory is shown once, under its latest started phase.
SEEN=" "
grep -v '^#' scripts/runs.txt | tail -r | while read -r HOST EXP TAG; do
  [ -n "$HOST" ] || continue
  CN=$EXP${TAG:+_$TAG}
  [[ "$SEEN" == *" $HOST/$EXP "* ]] && continue
  if [ -n "$TAG" ]; then
    ssh -o ConnectTimeout=15 -n "$HOST" "test -f ~/runs/$CN.console" 2>/dev/null || continue
  fi
  ssh -o ConnectTimeout=15 -n "$HOST" "test -f ~/runs/$EXP/lr_0.0003/log.jsonl" 2>/dev/null || continue
  SEEN="$SEEN$HOST/$EXP "
  echo "################ $HOST: $CN"
  ssh -o ConnectTimeout=15 -n "$HOST" "cd ~/register_dits && source .venv/bin/activate && \
    python scripts/monitor.py ~/runs/$EXP/lr_0.0003 2>&1 | tail -n +2; \
    grep -aq RUN_FINISHED ~/runs/$CN.console && echo '  status    FINISHED (training + evaluation)'; \
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  gpu       /'; \
    tmux ls 2>/dev/null | sed 's/^/  tmux      /'" || echo "  (unreachable)"
done
