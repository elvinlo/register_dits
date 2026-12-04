#!/usr/bin/env bash
# Continue decayed 70k runs on this host by re-warming the learning rate, one after another, once the job whose
# console is named first has finished:
#   bash scripts/rewarm_after.sh <console to wait for> <exp>=<config>[+key=value...] ...
#   e.g. bash scripts/rewarm_after.sh ~/runs/stage2_r9_long_decay.console stage2_r9_long=configs/stage2_r9.yaml
# Each job resumes ~/runs/<exp>/lr_0.0003 from last.pt (step $FROM, default 70000, where the lr has decayed to 0) with
# the piecewise-linear schedule FROM: 0 -> FROM+WARM: $PEAK -> HOLD: $PEAK -> TO: 0 (defaults 2000, 3e-4, 120000,
# 140000), keeps (and fully evaluates) a checkpoint every 20k steps, and stops early if neither the raw nor the EMA validation loss has
# improved for 5 validations (10k steps) after step 80000. Console: ~/runs/<exp>_rewarm.console, ending RUN_FINISHED.
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT=$1; shift
FROM=${FROM:-70000}; WARM=${WARM:-2000}; PEAK=${PEAK:-3.0e-4}; HOLD=${HOLD:-120000}; TO=${TO:-140000}
until grep -aq RUN_FINISHED "$WAIT" 2>/dev/null; do sleep 60; done
source .venv/bin/activate
for JOB in "$@"; do
  EXP=${JOB%%=*}; SPEC=${JOB#*=}; CONFIG=${SPEC%%+*}
  SETS=("train.lr_points=[[$FROM, 0.0], [$((FROM + WARM)), $PEAK], [$HOLD, $PEAK], [$TO, 0.0]]"
        "train.early_stop={start: 80000, patience: 5, metric: either}" "train.decay_start=null")
  [ "$SPEC" != "$CONFIG" ] && IFS=+ read -r -a EXTRA <<< "${SPEC#*+}" && SETS+=("${EXTRA[@]}")
  CON="$HOME/runs/${EXP}_rewarm.console"
  STEP=$(python -c "import torch; print(torch.load('$HOME/runs/$EXP/lr_0.0003/last.pt', map_location='cpu')['step'])")
  if [ "$STEP" != "$FROM" ]; then      # only continue from the end of the decayed run
    echo "$(date) $EXP: last.pt is at step $STEP, expected $FROM; skipped" | tee -a "$HOME/runs/queue.log" > "$CON"
    echo RUN_FINISHED >> "$CON"; continue
  fi
  echo "$(date) re-warming $EXP $FROM -> $TO: --config $CONFIG --set ${SETS[*]}" >> "$HOME/runs/queue.log"
  python scripts/baseline.py --config "$CONFIG" --data "$HOME/memory_maze" --out "$HOME/runs/$EXP" --lrs 3e-4 \
    --steps "$TO" --keep-every 20000 --set "${SETS[@]}" > "$CON" 2>&1
  echo RUN_FINISHED >> "$CON"
done
