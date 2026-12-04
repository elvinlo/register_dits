#!/usr/bin/env bash
# Q2 (register memory), preliminary: once the base run's console says RUN_FINISHED, fine-tune its final checkpoint on
# 128-frame clips in two arms that differ only in model.register_memory ("all": register-only layers see the registers
# of every earlier frame; "window": the last 8 frames, as in training), in parallel on this GPU, then evaluate the
# base model and both arms with scripts/memory_eval.py (error by time since the view was last seen).
#   bash scripts/q2_after.sh <base exp> <pattern>      e.g. bash scripts/q2_after.sh stage2_r9_long FRFRFRFRFRFRFRFRFR
# Outputs: ~/runs/q2/<arm>/ (training) and ~/q2/<name>.{npz,json} (evaluation); console ~/runs/q2_<base>.console.
# WAIT (default ~/runs/<base>_rewarm.console) names the console to wait for, e.g. ~/runs/<base>_cool.console from
# scripts/cooldown_after_stop.sh. The base checkpoint is copied to ~/runs/q2/<base>_base.pt first, so later writes to
# the base run's last.pt do not change what Q2 uses.
# T_MIN (default 8): first target frame evaluated. Use 65: fine-tuning keeps a clean prefix of more than half the
# 128-frame clip (p_prefix), so a model that sees all earlier registers never trains on a clean history shorter than
# 65 frames, and earlier targets are off-distribution for the "all" arm only. WEIGHTS (default "raw ema"): which
# weights of the arms to evaluate. ARMS (default "all window"): the model.register_memory value of each arm ("all",
# "window" or a number of frames N, e.g. "16 window"); every arm is compared with the "window" arm.
# EXTRA: more key=value overrides for the fine-tunes, e.g. "train.resume=true" to continue arms from their last.pt
# (with a new STEPS: before the decay starts the schedule does not depend on STEPS).
# SKIP_BASE=1 skips the base model's evaluation (when another host runs it, e.g. arms split across two GPUs).
set -uo pipefail
cd "$(dirname "$0")/.."
BASE=$1; PATTERN=$2
STEPS=${STEPS:-10000}; LR=${LR:-1.0e-4}; T_MIN=${T_MIN:-8}; WEIGHTS=${WEIGHTS:-raw ema}; ARMS=${ARMS:-all window}; SKIP_BASE=${SKIP_BASE:-0}; EXTRA=${EXTRA:-}
WAIT=${WAIT:-$HOME/runs/${BASE}_rewarm.console}
until grep -aq RUN_FINISHED "$WAIT" 2>/dev/null; do sleep 60; done
source .venv/bin/activate
mkdir -p "$HOME/runs/q2" "$HOME/q2"
CK="$HOME/runs/q2/${BASE}_base.pt"
cp "$HOME/runs/$BASE/lr_0.0003/last.pt" "$CK"
CON="$HOME/runs/q2_${BASE}.console"
EV="--data $HOME/memory_maze/prepared/eval --t-min $T_MIN"
{
  echo "$(date) q2: base $CK (copied from ~/runs/$BASE/lr_0.0003/last.pt, step $(python -c "import torch; print(torch.load('$CK', map_location='cpu')['step'])")), $STEPS steps at lr $LR, eval targets t >= $T_MIN, weights $WEIGHTS, arms $ARMS"
  for MEM in $ARMS; do
    python -m regdit.train configs/stage3a.yaml name="q2_${BASE}_${MEM}" run_dir="$HOME/runs/q2" init_from="$CK" \
      model.pattern="$PATTERN" model.register_memory="$MEM" data.train="$HOME/memory_maze/prepared/train" \
      data.val="$HOME/memory_maze/prepared/eval" train.steps="$STEPS" train.lr="$LR" train.decay_start=$((STEPS * 8 / 10)) \
      train.keep_every=0 train.quick_eval.enabled=false $EXTRA > "$HOME/runs/q2_${BASE}_${MEM}.console" 2>&1 &
  done
  wait
  echo "$(date) q2: fine-tunes done; evaluating"
  [ "$SKIP_BASE" = 1 ] || python scripts/memory_eval.py "$CK" $EV --raw-weights --out "$HOME/q2/${BASE}_base_raw"
  for W in $WEIGHTS; do
    for MEM in $ARMS; do      # the arms' evaluations share the GPU
      python scripts/memory_eval.py "$HOME/runs/q2/q2_${BASE}_${MEM}/last.pt" $EV $([ $W = raw ] && echo --raw-weights) \
        --out "$HOME/q2/${BASE}_${MEM}_${W}" &
    done
    wait
  done
  for W in $WEIGHTS; do
    for MEM in $ARMS; do
      [ "$MEM" = window ] && continue
      [ -f "$HOME/q2/${BASE}_window_${W}.npz" ] || continue
      python scripts/memory_eval.py --compare "$HOME/q2/${BASE}_${MEM}_${W}.npz" "$HOME/q2/${BASE}_window_${W}.npz" --labels "$MEM" window
    done
  done
  [ -f "$HOME/q2/${BASE}_window_raw.npz" ] && [ -f "$HOME/q2/${BASE}_base_raw.npz" ] && \
    python scripts/memory_eval.py --compare "$HOME/q2/${BASE}_window_raw.npz" "$HOME/q2/${BASE}_base_raw.npz" --labels window base
} >> "$CON" 2>&1
echo RUN_FINISHED >> "$CON"
