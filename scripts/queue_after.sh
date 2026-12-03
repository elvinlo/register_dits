#!/usr/bin/env bash
# On a GPU instance: wait until the current run has finished (its console log contains RUN_FINISHED), then start the
# next run with scripts/baseline.py. Launch it inside tmux so it survives disconnects:
#   tmux new-session -d -s next "bash scripts/queue_after.sh stage2_r4_long stage2_r6_long --config configs/stage2_r6.yaml"
# Arguments: <current experiment> <next experiment> [extra baseline.py arguments ...]
# The next run uses lr 3e-4, 50k steps, a kept checkpoint every 10k, writing to ~/runs/<next experiment>.
#
# Optional gate (a condition checked by a person or by the laptop session):
#   GATE=1                  after the current run finishes, also wait for the file ~/runs/<next experiment>.go
#   GATE_TIMEOUT_MIN=120    if the gate has not appeared after this many minutes, run the fallback instead
#   FALLBACK_NAME=...  FALLBACK_ARGS="..."   the fallback experiment and its extra baseline.py arguments
set -uo pipefail
cd "$(dirname "$0")/.."
CUR=$1; NEXT=$2; shift 2
ARGS=("$@")
until grep -aq RUN_FINISHED "$HOME/runs/$CUR.console" 2>/dev/null; do sleep 60; done
if [ -n "${GATE:-}" ]; then
  waited=0
  until [ -f "$HOME/runs/$NEXT.go" ]; do
    sleep 60; waited=$((waited + 1))
    if [ "${GATE_TIMEOUT_MIN:-0}" -gt 0 ] && [ "$waited" -ge "$GATE_TIMEOUT_MIN" ]; then
      echo "$(date) gate for $NEXT timed out after $waited min; running fallback ${FALLBACK_NAME:-none}" >> "$HOME/runs/queue.log"
      [ -n "${FALLBACK_NAME:-}" ] || exit 0
      NEXT=$FALLBACK_NAME; read -r -a ARGS <<< "${FALLBACK_ARGS:-}"
      break
    fi
  done
fi
echo "$(date) starting $NEXT ${ARGS[*]}" >> "$HOME/runs/queue.log"
source .venv/bin/activate
python scripts/baseline.py --data "$HOME/memory_maze" --out "$HOME/runs/$NEXT" --lrs 3e-4 --steps 50000 \
  --keep-every 10000 "${ARGS[@]}" > "$HOME/runs/$NEXT.console" 2>&1
echo RUN_FINISHED >> "$HOME/runs/$NEXT.console"
