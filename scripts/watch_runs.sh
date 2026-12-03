#!/usr/bin/env bash
# Background watcher for the runs in scripts/runs.txt (run from the laptop; bash).
#   bash scripts/watch_runs.sh       # every 10 min; exits with a report when any run newly FINISHES, errors
#                                    # (Traceback), logs a non-finite gradient, or is unfinished with no tmux
#                                    # session left on its host. Runs that have not started are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
remote() { ssh -o ConnectTimeout=30 -o BatchMode=yes -n "$1" "$2" 2>/dev/null; }
probe() {   # -> "BEGIN <console exists 0/1> <tracebacks> <finished> <nonfinite> <tmux sessions> END"
  remote "$1" "echo BEGIN \$(test -f ~/runs/$2.console && echo 1 || echo 0) \
    \$(grep -a -c Traceback ~/runs/$2.console 2>/dev/null || echo 0) \
    \$(grep -a -c RUN_FINISHED ~/runs/$2.console 2>/dev/null || echo 0) \
    \$(grep -a -c nonfinite_grad ~/runs/$2/lr_0.0003/log.jsonl 2>/dev/null || echo 0) \
    \$(tmux ls 2>/dev/null | wc -l) END"
}
DONE0=" "                                         # runs already finished when the watcher starts are not reported
while read -r HOST EXP; do
  [ -n "$HOST" ] && [ "${HOST:0:1}" != "#" ] || continue
  read -r B EX TB FIN NF TM E <<< "$(probe "$HOST" "$EXP")"
  [ "${B:-}" = BEGIN ] && [ "${FIN:-0}" != 0 ] && DONE0="$DONE0$HOST/$EXP "
done < scripts/runs.txt
while true; do
  while read -r HOST EXP; do
    [ -n "$HOST" ] && [ "${HOST:0:1}" != "#" ] || continue
    read -r B EX TB FIN NF TM E <<< "$(probe "$HOST" "$EXP")"
    [ "${B:-}" = BEGIN ] && [ "${E:-}" = END ] || continue      # unreachable: try again next round
    [ "$EX" = 1 ] || continue                                    # not started
    MSG=""
    [ "$TB" != 0 ] && MSG="ERROR (Traceback)"
    [ "$NF" != 0 ] && MSG="NON-FINITE GRADIENT x$NF"
    [ "$FIN" = 0 ] && [ "$TM" = 0 ] && MSG="NO TMUX SESSION (run not finished)"
    [ "$FIN" != 0 ] && [[ "$DONE0" != *" $HOST/$EXP "* ]] && MSG="${MSG:-FINISHED}"
    if [ -n "$MSG" ]; then
      echo "EVENT on $HOST ($EXP): $MSG"
      remote "$HOST" "tail -c 2000 ~/runs/$EXP.console" | tr '\r' '\n' | tail -10 | cut -c1-220
      exit 0
    fi
  done < scripts/runs.txt
  sleep 600
done
