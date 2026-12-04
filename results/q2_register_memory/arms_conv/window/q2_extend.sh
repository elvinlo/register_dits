R=$HOME/runs/q2/q2_stage2_r9_conv_window
cd ~/register_dits
until [ -f $R/last.pt ] && [ "$(.venv/bin/python -c "import torch; print(torch.load('$R/last.pt', map_location='cpu')['step'])" 2>/dev/null)" -ge 5000 ] 2>/dev/null; do sleep 20; done
tmux kill-session -t q2; sleep 2
pkill -f "name=q2_stage2_r9_con[v]_window"; sleep 15; pkill -9 -f "name=q2_stage2_r9_con[v]_window"; sleep 3
mv scripts/q2_after.sh.next scripts/q2_after.sh
echo "$(date) q2 arm window extended 18000 -> 25000 steps, resumed from last.pt at 5000 (decay 20000 -> 25000)" | tee -a ~/runs/queue.log >> ~/runs/q2_stage2_r9_conv.console
tmux new-session -d -s q2 "WAIT=$HOME/runs/stage2_r9_conv_relay.console T_MIN=65 WEIGHTS=raw STEPS=25000 ARMS=window SKIP_BASE=1 EXTRA=train.resume=true bash scripts/q2_after.sh stage2_r9_conv FRFRFRFRFRFRFRFRFR"
