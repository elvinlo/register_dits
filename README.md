# Register attention in small causal video DiTs

A ~49M-parameter causal video DiT (18 layers, width 384) trained on Memory Maze. Memory Maze is a dataset of
first-person 64×64 views of 3D mazes, with the agent's position and heading recorded.
- **Q1:** can some cross-frame layers be register-only, as in VGGT-Ω, without losing quality?
- **Q2:** do per-frame registers kept beyond the recent window work as memory?

CS 2883r course project. All experiments are finished (2026-12-04).

| Where | What |
|---|---|
| [paper/](paper/) | the paper (`main.tex`, `main.pdf`) |
| [results/README.md](results/README.md) | index of every experiment, one folder each with a README (what, command, results, reading) and every log, config, metric and sample |
| [results/CHECKPOINTS.md](results/CHECKPOINTS.md) | where the trained weights are |
| [PLAN.md](PLAN.md), [notes/design_decisions.md](notes/design_decisions.md) | the design as agreed before training, and the rationale for each choice |

## Results in brief

- **Q1: yes, at this scale.** Seven patterns were each trained from scratch with the same budget: stage 1 (no register-only layers), r2, r4, r6, r8, r9, and stage 1 without registers. All were trained for 50k steps and decayed to 70k. Every variant lands within, or near, the spread of two stage 1 seeds. That includes r9, whose patches see the past only through 8 registers per frame, at half of stage 1's FLOPs. Stage 1, r4, r6 and r9 were continued to 140k and stay level, with r4 the weakest throughout. Swapping in another clip's history shows the models switch from bypassing the registers (r2, r4) to relying on them (r6 and up).
- **Q2: no sign of register memory.** r9 was trained toward convergence (240k), then fine-tuned on 128-frame clips in two arms: the register-only layers see the registers of the last 16 frames vs the last 8. Over 25k steps each, the two arms are within about 1% v-MSE everywhere, including revisits of views last seen 64+ frames earlier. The 16-frame arm reads the older registers, but equally on revisits and first visits. Attention-by-lag, linear probes and a history swap agree: older registers act as general context, not view memory.

Details and numbers: [results/README.md](results/README.md).

## Configurations

| Config | Layer pattern | Role |
|---|---|---|
| `configs/stage1.yaml` | `FXFXFXFXFXFXFXFXFX` | standard model |
| `configs/stage2_r2.yaml` | `FXFXFXFRFXFXFXFRFX` | 2 of 9 cross-frame layers register-only (≈ VGGT-Ω's 21%) |
| `configs/stage2_r4.yaml` | `FXFRFXFRFXFRFXFRFX` | 4 of 9 register-only (ablation) |
| `configs/stage2_r6.yaml` | `FXFRFRFRFXFRFRFRFX` | 6 of 9 register-only |
| `configs/stage2_r8.yaml` | `FRFRFRFRFXFRFRFRFR` | 8 of 9 register-only (one full cross-frame layer, in the middle) |
| `configs/stage2_r9.yaml` | `FRFRFRFRFRFRFRFRFR` | all cross-frame layers register-only: patches see the past only through registers |
| `configs/stage1_noreg.yaml` | `FXFXFXFXFXFXFXFXFX` | standard model without registers (do registers alone change anything?) |
| `configs/stage2_r4_control.yaml`, `stage2_r6_control.yaml` | R layers → F | depth controls (not scheduled) |
| `configs/stage3a.yaml` | Q2 fine-tune | 128-frame clips; `model.register_memory` set per arm (`window`, `all`, or a number of frames), run by `scripts/q2_after.sh` |
| `configs/stage3b.yaml` | Q2 control | the same fine-tune with `register_memory: window` |

- **F** is within-frame attention. **X** is causal attention over all tokens of the last 8 frames. **R** is register-only cross-frame attention, which patch tokens skip.
- `model.register_memory` sets how far back the R layers see registers: `window` (the last 8 frames, as X), `all` (every earlier frame in the clip) or N frames.
- Every config shares the same training settings: AdamW, batch 64, 32-frame clips, EMA, `torch.compile`. The learning rate warms up to 3e-4 and stays constant.
- Schedules used for the reported runs (`--set train.lr_points=...`; exact commands in each experiment's README):
  - 50k steps constant, then a linear decay to 0 at 70k (`scripts/extend_after.sh`);
  - continued to 140k: re-warm to 3e-4, hold to 120k, decay to 0 (`scripts/rewarm_after.sh`);
  - r9 continued to 240k at 1e-4 (the Q2 base).
- Any config value can be overridden with `--set key=value`.

## Running on a GPU machine

**Machine:** 1× A100 80 GB, 12 CPU cores, about 100 GB disk.

**One-time setup:**
```bash
bash scripts/setup.sh        # venv + requirements + CPU tests; SKIP_TORCH=1 reuses the image's CUDA PyTorch
source .venv/bin/activate
export DATA=$HOME/memory_maze RUNS=$HOME/runs
```

**Data, first time only:** add `--download` to the first command. It fetches the eval set and one training archive (about 13 GB) and converts them.

**Long runs** (one per GPU, inside tmux):
```bash
python scripts/baseline.py --data $DATA --out $RUNS/stage1_long --lrs 3e-4 --steps 50000 --keep-every 10000
python scripts/baseline.py --config configs/stage2_r2.yaml --data $DATA --out $RUNS/stage2_r2_long --lrs 3e-4 --steps 50000 --keep-every 10000
python scripts/baseline.py ... --set train.seed=1     # a second seed of the same run
```
`baseline.py` trains, then evaluates the final checkpoint and every kept checkpoint. Rerunning the same command
resumes training, or only (re-)evaluates if the run is finished. `--steps 5000` with several `--lrs` gives a quick
learning-rate sweep.

**During a run:**
- the console prints one progress line every 100 steps and one validation line every 2,000 steps;
- every kept checkpoint (every 10k steps) gets a **quick evaluation** of 16 clips × 8 frames, so sample quality can be followed mid-run.

**Health check:**
```bash
python scripts/monitor.py $RUNS/stage1_long/lr_0.0003 $RUNS/stage2_r2_long/lr_0.0003
```
It prints progress and ETA, the loss trend over the last 5k steps, loss spikes, gradient norms, the validation trend
(with a PLATEAU? flag below 2% per 5k steps), and quick or full evaluations against the copy-frame baselines.

**Results:**
- `python scripts/summarize.py <out>` writes tables and plots.
- `python scripts/plot_curves.py <run dirs> --labels ... --out fig` makes a paper-style loss figure.
- `bash scripts/pack_results.sh <out> x.tgz` bundles everything except checkpoints.

## What each run saves (`<out>/lr_<lr>/`)

| Path | Contents |
|---|---|
| `config.yaml`, `run_info_<step>.json` | exact configuration; environment (GPU, torch, host, git commit and whether the tree had uncommitted changes) |
| `log.jsonl` | **Every 100 steps:** loss mean/std/min/max/smoothed; v-MSE at low/mid/high noise; gradient norm mean and max; learning rate; speed; data-wait share; peak memory. **Every 2k steps:** validation loss and fixed-noise errors for raw and EMA weights. **Events:** `quick_eval`, `nonfinite_grad`, `done`. |
| `last.pt`, `ckpts/step*.pt` | latest checkpoint (model, EMA, optimizer); kept checkpoints (model, EMA) |
| `eval/step<N>.json`, `_perclip.npz`, `_samples.{png,mp4}`, `_testloss.json` | full evaluation: test loss on 256 clips; generation on 64 clips × 24 frames; rollout, teacher-forced and copy baselines; samples |
| `eval/step<N>_quick.*` | quick evaluation of a kept checkpoint during training |
| `../console_*.log`, `../summary/` | console output; tables and plots across runs |

## Code
- `regdit/model.py`: the DiT, with layer types picked by a pattern string and the register window set by `register_memory`.
- `regdit/diffusion.py`: diffusion-forcing loss with a clean prefix, and the sampler.
- `regdit/data.py`: data conversion and clip sampling.
- `regdit/train.py`: training.
- `regdit/evaluate.py`: generation metrics.
- `regdit/diagnostics.py`: attention hooks, probes and path interventions shared by the diagnostic scripts.
- `regdit/metrics.py`, `regdit/flops.py`: metric and FLOPs helpers.
- `scripts/`, by purpose:
  - **training and evaluation:** `baseline.py` (train, then evaluate), `setup.sh`, `download_memory_maze.py`, `inspect_data.py`;
  - **Q1 analysis:** `diagnose.py` (attention statistics, probes, path swaps), `compare_samples.py`, `plot_runs.py`, `plot_curves.py`, `plot_continuations.py`, `summarize.py`;
  - **Q2:** `memory_eval.py` (error by revisit gap; `--swap-older`, `--register-memory`), `q2_diagnose.py` (attention by lag, register probes), `plot_q2.py`;
  - **paper:** `paper_numbers.py` (Table 1's paired differences, Figure 2), `paper_samples.py` (appendix samples);
  - **running on rented GPUs:** `monitor.py`, `check_all.sh`, `watch_runs.sh` and `runs.txt` (which run was on which host), `queue_after.sh`, `extend_after.sh`, `rewarm_after.sh`, `restart_rewarm.sh`, `cooldown_after_stop.sh`, `q2_after.sh`, `pack_results.sh`.
- Tests: `python -m pytest -q tests` (21 tests, about 40 s). They cover masks and causality, register routing and the register window, windowed attention, data, diagnostics, and a dry run of the whole pipeline. All pass on the submitted code (2026-12-04; Python 3.12, torch 2.12).
