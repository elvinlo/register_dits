# Stage 1: standard model, seed 1 (50k steps)

- **What:** identical to [stage1_long](../stage1_long/) (pattern `FXFXFXFXFXFXFXFXFX`, 8 registers per frame, 48.7M parameters, 5.25 GFLOPs per frame), except for `train.seed=1`. The seed changes the initialization, the data order and the noise.
- **Training:** 1× A100 80 GB, 0.62 s/step, 8.7 h, 59 GB peak memory.
- **Where:** instance tnr-3, `~/runs/stage1_long_seed1/lr_0.0003/`. Checkpoints stay there.
- **Command:** `python scripts/baseline.py --data ~/memory_maze --out ~/runs/stage1_long_seed1 --lrs 3e-4 --steps 50000 --keep-every 10000 --set train.seed=1`
- **Code:** commit 8c9d20f, clean tree.

## Training health
No non-finite gradients and no loss spikes. The EMA validation loss still fell 5.9% over the last 5k steps.

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps, EMA weights)

| Step | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|
| 10k | 0.000496 | 17.96 / 0.576 / 0.296 | 22.73 / 0.105 |
| 20k | 0.000311 | 19.61 / 0.621 / 0.251 | 28.47 / 0.034 |
| 30k | 0.000252 | 20.63 / 0.650 / 0.223 | 29.98 / 0.025 |
| 40k | 0.000219 | 21.21 / 0.665 / 0.213 | 30.97 / 0.021 |
| **50k** | **0.000198** | **21.36 / 0.670 / 0.212** | **31.81 / 0.018** |
| copy baselines | | 17.27 / 0.543 / 0.300 | 21.54 / 0.122 |

## Seed spread (seed 1 − seed 0, paired over the same 64 clips, mean ± SEM)
| Measure | Difference |
|---|---|
| Teacher-forced PSNR | **+0.59 ± 0.05 dB** |
| Rollout PSNR | +0.29 ± 0.19 dB |
| Test loss | −7.5% |

The seed effect on teacher-forced PSNR is clearly larger than the evaluation noise. Differences of about half a dB between single runs should therefore not be read as architecture effects.

## Diagnostics (`diagnostics/step20000/`, `diagnostics/step50000/`)
Rise in v-MSE when a path is cut, for noise 0.2 / 0.5 / 0.8:

| Cut | 20k | 50k | seed 0 at 50k |
|---|---|---|---|
| `x_past_reg` | +4.6 / +3.8 / +2.3% | +5.9 / +4.2 / +2.4% | +14 / +12 / +6% |
| `x_past_patch` | +14 / +37 / +104% | +21 / +63 / +165% | +29 / +64 / +147% |
| `x_swap` | +54 / +214 / +374% | +194 / +445 / +540% | +210 / +448 / +476% |

- The reliance on past patches and on a correct history matches seed 0.
- The reliance on past registers differs between seeds by more than a factor of two, so differences of that size between models are not meaningful.
- **Probes at 50k** (best layer, test R²; lags 0 / 1 / 4 / 8 / 16):
  - pose: registers 1.00 / 0.78 / 0.84 / 0.74 / 0.46; patches 0.84 / 0.85 / 0.69 / 0.52 / 0.34.
  - thumbnail: registers 0.87 / 0.79 / 0.62 / 0.42 / 0.20; patches 0.83 / 0.73 / 0.48 / 0.28 / 0.19.
  - Within about 0.05 of seed 0, r2 and r4.
