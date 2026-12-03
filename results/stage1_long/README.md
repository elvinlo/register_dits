# Stage 1: standard model, seed 0 (50k steps)

- **What:** the 18-layer standard model, pattern `FXFXFXFXFXFXFXFXFX` (all 9 cross-frame layers are full causal attention over the last 8 frames), with 8 registers per frame.
  - 48.7M parameters, 5.25 GFLOPs per frame.
  - This is the reference for every stage-2 variant. The second seed is in [stage1_long_seed1](../stage1_long_seed1/).
- **Training:** lr 3e-4, AdamW, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps. 1× A100 80 GB, 0.61 s/step, 8.6 h, 59 GB peak memory.
- **Where:** instance tnr-0, `~/runs/stage1_long/lr_0.0003/`. Checkpoints stay there.
- **Command:** `python scripts/baseline.py --data ~/memory_maze --out ~/runs/stage1_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit 23576a1. `run_info_0.json` marks the tree as dirty: this run started before `.venv/` was added to `.gitignore`, so the untracked virtualenv counted. The only change between 23576a1 and 8c9d20f (used by the stage-2 runs) is that `.gitignore` entry, so the code is identical.

## Training health
- No non-finite gradients and no loss spikes.
- The EMA validation loss still fell 5.6% over the last 5k steps.

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps, EMA weights)

| Step | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|
| 10k | 0.000505 | 17.65 / 0.570 / 0.303 | 22.47 / 0.111 |
| 20k | 0.000323 | 19.56 / 0.620 / 0.245 | 28.04 / 0.036 |
| 30k | 0.000267 | 20.22 / 0.641 / 0.231 | 29.48 / 0.027 |
| 40k | 0.000235 | 20.84 / 0.659 / 0.214 | 30.44 / 0.022 |
| **50k** | **0.000214** | **21.07 / 0.668 / 0.215** | **31.22 / 0.020** |
| copy baselines | | 17.27 / 0.543 / 0.300 (last context frame) | 21.54 / 0.122 (true previous frame) |

The rollout PSNR SEM is about 0.4 dB at 40k–50k.

## Samples
- They look like r2's and r4's on the same clips: geometry and camera tracking are good, and newly revealed regions are invented.
- **Small targets visible in the context are kept in teacher-forced frames, but dropped or recolored in rollouts.** The register variants show the same behavior, so it is not caused by register-only layers.

## Diagnostics (`diagnostics/step20000/`, `diagnostics/step50000/`)
Stage 1 has no R layers, so only the X-layer cuts apply. Rise in v-MSE when a path is cut, for noise 0.2 / 0.5 / 0.8:

| Cut | 20k | 50k |
|---|---|---|
| `x_past_reg`: X layers can't attend to past registers | +7.5 / +8 / +5% | +14 / +12 / +6% |
| `x_past_patch`: X layers can't attend to past patches | +15 / +39 / +97% | +29 / +64 / +147% |
| `x_swap`: X layers read a different clip's past | +45 / +183 / +298% | +210 / +448 / +476% |

- Even with full attention everywhere, the model reads earlier frames mostly through their patches.
- Past registers carry a small share: +6–14% at 50k. Seed 1 gives +2–6% for the same cut ([stage1_long_seed1](../stage1_long_seed1/)), and r2 and r4 give +4–7%. The seed spread is as large as any difference between models, so this cut does not show register traffic moving into the R layers.
- **Probes at 50k** (best layer, test R²; lags 0 / 1 / 4 / 8 / 16):
  - pose relative to frame t−k: registers 0.99 / 0.70 / 0.78 / 0.69 / 0.45; patches 0.84 / 0.85 / 0.67 / 0.52 / 0.36.
  - 8×8 thumbnail: registers 0.82 / 0.73 / 0.59 / 0.40 / 0.19; patches 0.82 / 0.73 / 0.51 / 0.30 / 0.19.
  - These are nearly the same as r2's and r4's, so registers summarize pose and recent motion whether or not register-only layers exist.
