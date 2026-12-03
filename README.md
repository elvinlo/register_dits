# Register attention in small causal video DiTs

A ~49M-parameter causal video DiT (18 layers, width 384) trained on Memory Maze. Memory Maze is a dataset of
first-person 64×64 views of 3D mazes, with the agent's position and heading recorded.
- **Q1:** can some cross-frame layers be register-only, as in VGGT-Ω, without losing quality?
- **Q2:** do per-frame registers kept beyond the recent window work as memory?

Design and stages: [PLAN.md](PLAN.md). Rationale for each choice: [notes/design_decisions.md](notes/design_decisions.md).
Finished experiments: [results/README.md](results/README.md).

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
| `configs/stage3a.yaml`, `stage3b.yaml` | chosen stage-2 variant | register memory beyond the window vs window-only control (later) |

- **F** is within-frame attention. **X** is causal attention over all tokens of the last 8 frames. **R** is register-only cross-frame attention, which patch tokens skip.
- Every config shares the same settings: learning rate 3e-4 constant after warmup, AdamW, batch 64, 32-frame clips, EMA, `torch.compile`.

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
- `regdit/model.py`: the DiT, with layer types picked by a pattern string.
- `regdit/diffusion.py`: diffusion-forcing loss with a clean prefix, and the sampler.
- `regdit/data.py`: data conversion and clip sampling.
- `regdit/train.py`: training.
- `regdit/evaluate.py`: generation metrics.
- `regdit/metrics.py`, `regdit/flops.py`: metric and FLOPs helpers.
- `scripts/`: runner (`baseline.py`), `monitor.py`, `summarize.py`, `plot_curves.py`, `pack_results.sh`, `setup.sh`, data download and inspection.
- Tests: `python -m pytest -q tests`. These cover masks and causality, register routing, windowed attention, data, and a CPU dry run of the whole pipeline (about 45 s).
