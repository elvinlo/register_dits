#!/usr/bin/env bash
# Resume finished 50k runs on this host with a linear learning-rate decay to 0 over the added steps
# (warmup-stable-decay), one after another, once the run currently training here has finished.
#   bash scripts/extend_after.sh <running exp> <exp>=<config>[+key=value...] ...
#   e.g. bash scripts/extend_after.sh stage2_r6_long stage2_r6_long=configs/stage2_r6.yaml \
#            stage2_r4_long=configs/stage2_r4.yaml stage1_long_seed1=configs/stage1.yaml+train.seed=1
# Each job resumes ~/runs/<exp>/lr_0.0003 from last.pt (step 50000) to $TO (default 70000), decaying from $FROM
# (default 50000); its console goes to ~/runs/<exp>_decay.console, ending with RUN_FINISHED.
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT=$1; shift
FROM=${FROM:-50000}; TO=${TO:-70000}
until grep -aq RUN_FINISHED "$HOME/runs/$WAIT.console" 2>/dev/null; do sleep 60; done
source .venv/bin/activate
for JOB in "$@"; do
  EXP=${JOB%%=*}; SPEC=${JOB#*=}; CONFIG=${SPEC%%+*}
  SETS=(train.decay_start=$FROM)
  [ "$SPEC" != "$CONFIG" ] && IFS=+ read -r -a EXTRA <<< "${SPEC#*+}" && SETS+=("${EXTRA[@]}")
  CON="$HOME/runs/${EXP}_decay.console"
  STEP=$(python -c "import torch; print(torch.load('$HOME/runs/$EXP/lr_0.0003/last.pt', map_location='cpu')['step'])")
  if [ "$STEP" != "$FROM" ] && [ "$STEP" -lt "$TO" ]; then      # only resume from the end of the 50k run
    echo "$(date) $EXP: last.pt is at step $STEP, expected $FROM; skipped" | tee -a "$HOME/runs/queue.log" > "$CON"
    echo RUN_FINISHED >> "$CON"; continue
  fi
  echo "$(date) extending $EXP to $TO (decay from $FROM): --config $CONFIG --set ${SETS[*]}" >> "$HOME/runs/queue.log"
  python scripts/baseline.py --config "$CONFIG" --data "$HOME/memory_maze" --out "$HOME/runs/$EXP" --lrs 3e-4 \
    --steps "$TO" --keep-every 10000 --set "${SETS[@]}" > "$CON" 2>&1
  echo RUN_FINISHED >> "$CON"
done
