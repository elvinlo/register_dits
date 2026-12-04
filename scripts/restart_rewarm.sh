#!/usr/bin/env bash
# Restart a running 70k -> 140k continuation (scripts/rewarm_after.sh, tmux "rewarm") with changed settings, from its
# next checkpoint: wait until ~/runs/<exp>/lr_0.0003/last.pt is at step >= MIN, stop the run, and resume it from
# last.pt with the same schedule and the extra --set values (records logged after the checkpoint are dropped on resume).
#   bash scripts/restart_rewarm.sh <exp>=<config> <MIN> [key=value ...]
#   e.g. bash scripts/restart_rewarm.sh stage2_r6_long=configs/stage2_r6.yaml 100000 \
#            "train.early_stop={start: 80000, patience: 5, metric: either}"
# Output is appended to ~/runs/<exp>_rewarm.console, which again ends with RUN_FINISHED (so cooldown_after_stop.sh and
# q2_after.sh, waiting on it, carry on as before).
set -uo pipefail
cd "$(dirname "$0")/.."
JOB=$1; MIN=$2; shift 2
EXP=${JOB%%=*}; CONFIG=${JOB#*=}
FROM=${FROM:-70000}; WARM=${WARM:-2000}; PEAK=${PEAK:-3.0e-4}; HOLD=${HOLD:-120000}; TO=${TO:-140000}
RUN="$HOME/runs/$EXP"; CON="$HOME/runs/${EXP}_rewarm.console"
source .venv/bin/activate
step() { python -c "import torch; print(torch.load('$RUN/lr_0.0003/last.pt', map_location='cpu')['step'])" 2>/dev/null || echo 0; }
until [ "$(step)" -ge "$MIN" ]; do sleep 30; done
S=$(step)
tmux kill-session -t rewarm 2>/dev/null
pkill -f "baseline.py .*--out $RUN " ; sleep 20; pkill -9 -f "baseline.py .*--out $RUN " 2>/dev/null; sleep 5
SETS=("train.lr_points=[[$FROM, 0.0], [$((FROM + WARM)), $PEAK], [$HOLD, $PEAK], [$TO, 0.0]]" "train.decay_start=null" "$@")
echo "$(date) restarting $EXP from last.pt (step $S): --config $CONFIG --set ${SETS[*]}" | tee -a "$HOME/runs/queue.log" >> "$CON"
tmux new-session -d -s rewarm "cd $PWD && source .venv/bin/activate && python scripts/baseline.py --config '$CONFIG' \
  --data '$HOME/memory_maze' --out '$RUN' --lrs 3e-4 --steps $TO --keep-every 20000 --set $(printf "'%s' " "${SETS[@]}") \
  >> '$CON' 2>&1; echo RUN_FINISHED >> '$CON'"
echo "restarted $EXP at step $S"
