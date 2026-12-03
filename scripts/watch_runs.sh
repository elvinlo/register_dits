#!/usr/bin/env bash
# Background watchers for the long runs (run from the laptop; bash, not zsh).
#   bash scripts/watch_runs.sh crash        # exits with a report when any run errors, finishes, logs a non-finite
#                                           # gradient, or loses its tmux session (checks every 10 min)
#   bash scripts/watch_runs.sh step 10000   # exits with a health report once every run has passed the given step
# Instance -> experiment mapping is in RUNS (same as check_all.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS=(
  "tnr-0 stage1_long"
  "tnr-1 stage2_r2_long"
  "tnr-2 stage2_r4_long"
  "tnr-3 stage1_long_seed1"
)
MODE=${1:?crash or step}
remote() { ssh -o ConnectTimeout=30 -o BatchMode=yes "$1" "$2" 2>/dev/null; }

case $MODE in
  crash)
    while true; do
      for r in "${RUNS[@]}"; do
        read -r HOST EXP <<< "$r"
        OUT=$(remote "$HOST" "echo BEGIN \$(grep -a -c -E 'Traceback|RUN_FINISHED' ~/runs/$EXP.console) \
          \$(grep -a -c nonfinite_grad ~/runs/$EXP/lr_0.0003/log.jsonl) \
          \$(tmux has-session -t main 2>/dev/null && echo alive || echo NO_TMUX) END")
        read -r B ERR NF TM E <<< "$OUT"
        [ "${B:-}" = "BEGIN" ] && [ "${E:-}" = "END" ] || continue      # unreachable: try again next round
        if [ "$ERR" != "0" ] || [ "$NF" != "0" ] || [ "$TM" != "alive" ]; then
          echo "EVENT on $HOST ($EXP): error-or-finished=$ERR nonfinite=$NF tmux=$TM"
          remote "$HOST" "tail -c 2000 ~/runs/$EXP.console" | tr '\r' '\n' | tail -10 | cut -c1-220
          exit 0
        fi
      done
      sleep 600
    done ;;
  step)
    TARGET=${2:?step}
    while true; do
      ok=0
      for r in "${RUNS[@]}"; do
        read -r HOST EXP <<< "$r"
        S=$(remote "$HOST" "grep -a '\"loss\"' ~/runs/$EXP/lr_0.0003/log.jsonl | tail -1 | python3 -c 'import sys,json; print(json.loads(sys.stdin.read())[\"step\"])'")
        [[ "$S" =~ ^[0-9]+$ ]] && [ "$S" -ge "$TARGET" ] && ok=$((ok + 1))
      done
      [ "$ok" = "${#RUNS[@]}" ] && break
      sleep 300
    done
    bash scripts/check_all.sh 2>&1 | cut -c1-260 ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
