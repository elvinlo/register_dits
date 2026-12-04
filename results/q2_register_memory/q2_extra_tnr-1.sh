cd ~/register_dits && source .venv/bin/activate
EV="--data $HOME/memory_maze/prepared/eval --t-min 65"
echo "$(date) q2 extra evals: arm 16 cut to an 8-frame register window at inference (raw); arm 16 EMA" | tee -a ~/runs/queue.log
python scripts/memory_eval.py ~/runs/q2/q2_stage2_r9_conv_16/last.pt $EV --raw-weights --register-memory window --out ~/q2/stage2_r9_conv_16cut8_raw > ~/runs/q2_cut8.console 2>&1 &
python scripts/memory_eval.py ~/runs/q2/q2_stage2_r9_conv_16/last.pt $EV --out ~/q2/stage2_r9_conv_16_ema > ~/runs/q2_16ema.console 2>&1 &
wait; echo RUN_FINISHED
