#!/usr/bin/env bash
# Background watcher for the runs in scripts/runs.txt (run from the laptop; bash).
#   bash scripts/watch_runs.sh       # every 10 min; exits with a report when any run newly FINISHES, errors
#                                    # (Traceback), logs a non-finite gradient, or is unfinished with no tmux
#                                    # session left on its host. Runs that have not started are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
remote() { ssh -o ConnectTimeout=30 -o BatchMode=yes -n "$1" "$2" 2>/dev/null; }
probe() {   # $1 host, $2 console name, $3 run dir -> "BEGIN <console exists 0/1> <tracebacks> <finished> <nonfinite> <tmux> END"
  # counts via `cat f | grep -c`: always exactly one number (grep -c prints 0 AND exits 1 on no match, so the
  # earlier `grep -c ... || echo 0` printed two numbers, shifted the fields and made every probe look unreachable)
  remote "$1" "echo BEGIN \$(test -f ~/runs/$2.console && echo 1 || echo 0) \
    \$(cat ~/runs/$2.console 2>/dev/null | grep -a -c Traceback) \
    \$(cat ~/runs/$2.console 2>/dev/null | grep -a -c RUN_FINISHED) \
    \$(cat ~/runs/$3/lr_0.0003/log.jsonl 2>/dev/null | grep -a -c nonfinite_grad) \
    \$(tmux ls 2>/dev/null | wc -l) END"
}
# runs.txt lines: <host> <exp> [<tag>]; a tag (e.g. "decay") is a later phase of the same run directory, with its
# own console ~/runs/<exp>_<tag>.console
DONE0=" "                                         # runs already finished when the watcher starts are not reported
while read -r HOST EXP TAG; do
  [ -n "$HOST" ] && [ "${HOST:0:1}" != "#" ] || continue
  CN=$EXP${TAG:+_$TAG}
  read -r B EX TB FIN NF TM E <<< "$(probe "$HOST" "$CN" "$EXP")"
  [ "${B:-}" = BEGIN ] && [ "${FIN:-0}" != 0 ] && DONE0="$DONE0$HOST/$CN "
done < scripts/runs.txt
while true; do
  while read -r HOST EXP TAG; do
    [ -n "$HOST" ] && [ "${HOST:0:1}" != "#" ] || continue
    CN=$EXP${TAG:+_$TAG}
    read -r B EX TB FIN NF TM E <<< "$(probe "$HOST" "$CN" "$EXP")"
    if [ "${B:-}" != BEGIN ] || [ "${E:-}" != END ]; then          # unreachable or garbled: try again next round
      echo "$(date '+%H:%M') probe failed for $HOST/$CN" >&2; continue
    fi
    [ "$EX" = 1 ] || continue                                    # not started
    MSG=""
    [ "$TB" != 0 ] && MSG="ERROR (Traceback)"
    [ "$NF" != 0 ] && MSG="NON-FINITE GRADIENT x$NF"
    [ "$FIN" = 0 ] && [ "$TM" = 0 ] && MSG="NO TMUX SESSION (run not finished)"
    [ "$FIN" != 0 ] && [[ "$DONE0" != *" $HOST/$CN "* ]] && MSG="${MSG:-FINISHED}"
    if [ -n "$MSG" ]; then
      echo "EVENT on $HOST ($CN): $MSG"
      remote "$HOST" "tail -c 2000 ~/runs/$CN.console" | tr '\r' '\n' | tail -10 | cut -c1-220
      exit 0
    fi
  done < scripts/runs.txt
  sleep 600
done
