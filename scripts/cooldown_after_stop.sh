#!/usr/bin/env bash
# After a 70k -> 140k continuation (scripts/rewarm_after.sh) has finished: if it stopped early (EMA validation loss not
# improving) while the learning rate was still up, resume it from the stopping step S and decay the learning rate
# linearly to 0, so its final checkpoint is decayed like every other model's. The decay length is DEC (default 20000,
# as for 50k -> 70k) scaled by lr(S) / PEAK, i.e. the same slope as the scheduled decay; under 1000 steps it is skipped.
#   bash scripts/cooldown_after_stop.sh <exp>=<config>[+key=value...]
#   e.g. bash scripts/cooldown_after_stop.sh stage2_r9_long=configs/stage2_r9.yaml
# Waits for ~/runs/<exp>_rewarm.console to end with RUN_FINISHED; console ~/runs/<exp>_cool.console, which always
# ends with RUN_FINISHED (also when nothing had to be done), so later jobs can wait on it.
set -uo pipefail
cd "$(dirname "$0")/.."
JOB=$1
EXP=${JOB%%=*}; SPEC=${JOB#*=}; CONFIG=${SPEC%%+*}
FROM=${FROM:-70000}; WARM=${WARM:-2000}; PEAK=${PEAK:-3.0e-4}; HOLD=${HOLD:-120000}; TO=${TO:-140000}; DEC=${DEC:-20000}
CON="$HOME/runs/${EXP}_cool.console"
until grep -aq RUN_FINISHED "$HOME/runs/${EXP}_rewarm.console" 2>/dev/null; do sleep 60; done
source .venv/bin/activate
read -r S N LRS < <(python - "$HOME/runs/$EXP/lr_0.0003/log.jsonl" <<EOF
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
st = [r["step"] for r in rows if r.get("event") == "early_stop"]
if not st:
    print(0, 0, 0); sys.exit()
s = st[-1]
pts = [($FROM, 0.0), ($FROM + $WARM, $PEAK), ($HOLD, $PEAK), ($TO, 0.0)]
lr = pts[-1][1]
for (a, x), (b, y) in zip(pts, pts[1:]):
    if a <= s <= b:
        lr = x + (y - x) * (s - a) / (b - a); break
print(s, round($DEC * lr / $PEAK), lr)
EOF
)
if [ "$S" = 0 ] || [ "$N" -lt 1000 ]; then
  echo "$(date) $EXP: no early stop needing a cooldown (stop step $S, decay $N steps)" | tee -a "$HOME/runs/queue.log" > "$CON"
  echo RUN_FINISHED >> "$CON"; exit 0
fi
E=$((S + N))
SETS=("train.lr_points=[[$S, $LRS], [$E, 0.0]]" "train.early_stop=null" "train.decay_start=null")
[ "$SPEC" != "$CONFIG" ] && IFS=+ read -r -a EXTRA <<< "${SPEC#*+}" && SETS+=("${EXTRA[@]}")
echo "$(date) cooling $EXP after its early stop at $S: lr $LRS -> 0 at $E: --config $CONFIG --set ${SETS[*]}" >> "$HOME/runs/queue.log"
python scripts/baseline.py --config "$CONFIG" --data "$HOME/memory_maze" --out "$HOME/runs/$EXP" --lrs 3e-4 \
  --steps "$E" --keep-every 20000 --set "${SETS[@]}" > "$CON" 2>&1
echo RUN_FINISHED >> "$CON"
