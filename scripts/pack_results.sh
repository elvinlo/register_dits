#!/usr/bin/env bash
# Bundle everything needed for analysis (no checkpoints) into one archive to share:
#   bash scripts/pack_results.sh $RUNS results_$(date +%m%d).tgz
# Includes per run: config.yaml, run_info_*.json, log.jsonl, console.log, eval/*.json, eval/*_perclip.npz,
# eval/*_samples.{png,mp4}; plus summary/ (table and plots). Excludes all *.pt checkpoints.
set -euo pipefail
RUNS=${1:?runs dir}; OUT=${2:-results.tgz}
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
python "$(dirname "$0")/summarize.py" "$RUNS" || true
cd "$RUNS"
ITEMS=(); for d in */; do ITEMS+=("${d%/}"); done; for f in *.log; do [ -e "$f" ] && ITEMS+=("$f"); done
tar --exclude='*.pt' --exclude='*.pt.tmp' -czf "$OUT" "${ITEMS[@]}"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
