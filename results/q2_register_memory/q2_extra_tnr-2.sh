cd ~/register_dits && source .venv/bin/activate
python scripts/memory_eval.py ~/runs/q2/q2_stage2_r9_conv_window/last.pt --data $HOME/memory_maze/prepared/eval --t-min 65 --out ~/q2/stage2_r9_conv_window_ema > ~/runs/q2_winema.console 2>&1
echo RUN_FINISHED
