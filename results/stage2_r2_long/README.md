# Stage 2, r2: 2 of 9 cross-frame layers register-only (50k steps)

- **What:** the 18-layer model with pattern `FXFXFXFRFXFXFXFRFX`.
  - Layers 8 and 16 are register-only (R): 22% of the cross-frame layers, close to VGGT-Ω's 21%.
  - 48.7M parameters, 4.67 GFLOPs per frame, against 5.25 for stage 1 (11% less).
- **Training:** lr 3e-4, AdamW, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps.
  - 1× A100 80 GB, 0.53 s/step, 7.6 h, 52 GB peak memory.
  - Stage 1 takes 0.61 s/step.
- **Where:** instance tnr-1, `~/runs/stage2_r2_long/lr_0.0003/`. Checkpoints stay there.
- **Command:** `python scripts/baseline.py --config configs/stage2_r2.yaml --data ~/memory_maze --out ~/runs/stage2_r2_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit 8c9d20f, clean tree (see `lr_0.0003/run_info_0.json`).

## Training health
- No non-finite gradients.
- Two transient loss spikes early on, at steps 2.3k and 3k (max/mean 3.6 and 3.2 within a logging window). Both self-corrected.
- The EMA validation loss still fell 5.6% over the last 5k steps.

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps, EMA weights)

| Step | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|
| 10k | 0.000512 | 17.65 / 0.567 / 0.308 | 22.31 / 0.116 |
| 20k | 0.000327 | 19.66 / 0.620 / 0.246 | 28.13 / 0.036 |
| 30k | 0.00027 | 20.41 / 0.642 / 0.230 | 29.52 / 0.027 |
| 40k | 0.00024 | 20.89 / 0.658 / 0.216 | 30.42 / 0.022 |
| **50k** | **0.000218** | **20.86 / 0.654 / 0.218** | **31.15 / 0.020** |
| copy baselines | | 17.27 / 0.543 / 0.300 (last context frame) | 21.54 / 0.122 (true previous frame) |

- **Rollout PSNR** levelled off between 40k and 50k (SEM about 0.4 dB), while the test loss and teacher-forced PSNR kept improving.
- **Against r4 at 50k**, on the same clips, the two are equal within the error:
  - r4: rollout 21.07, teacher-forced 30.74, test loss 0.000228.
  - r2: rollout 20.86, teacher-forced 31.15, test loss 0.000218.

## Comparison with stage 1 (final, 50k steps, same 64 clips)

| Model | Test loss | Rollout PSNR | Teacher-forced PSNR | GFLOPs/frame |
|---|---|---|---|---|
| Stage 1, seed 0 | 0.000214 | 21.07 | 31.22 | 5.25 |
| Stage 1, seed 1 | 0.000198 | 21.36 | 31.81 | 5.25 |
| r2 (seed 0) | 0.000218 | 20.86 | 31.15 | 4.67 |
| r4 (seed 0) | 0.000228 | 21.07 | 30.74 | 4.09 |

Paired per-clip differences (mean ± SEM over 64 clips):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| Stage 1: seed 1 − seed 0 | +0.59 ± 0.05 | +0.29 ± 0.19 |
| r2 − stage 1 seed 0 | −0.07 ± 0.05 | −0.21 ± 0.23 |
| r4 − stage 1 seed 0 | −0.48 ± 0.05 | −0.00 ± 0.24 |

- **Same seed:** r2, r4 and stage 1 seed 0 start from the same initialization and see the same data.
  - **r2 matches stage 1.**
  - **r4 is 0.48 dB lower on teacher-forced PSNR.** That gap is clearly beyond evaluation noise, but smaller than the 0.59 dB between the two stage 1 seeds.
- **Rollout PSNR** separates none of the models.
- **Test loss:** r2 is 2% above stage 1 seed 0, and r4 is 6.5% above. The two stage 1 seeds differ by 7.5%.
- **Per unit of compute**, r2 and r4 are cheaper (11% and 22% fewer FLOPs per frame), and their quality loss is no larger than the seed-to-seed spread.

## Samples (`lr_0.0003/eval/step0050000_samples.png`; rows per clip: ground truth, rollout, teacher-forced)
These look the same as r4's on the same clips, and fail in the same ways:
- **Geometry and camera motion** are followed for all 24 frames.
- **Newly revealed corridors are invented**, often identically in r2 and r4 (clip 3: a salmon wall instead of yellow).
- **Teacher-forced frames keep the small targets.**
- **Rollouts bring targets back with the right color for that maze** (red in clip 3, green in clip 2), **but at the wrong place and size.** The objects grow as the camera approaches.

## Diagnostics (`diagnostics/step20000/`, `diagnostics/step50000/`)
Rise in v-MSE when an attention path is cut at inference, for noise 0.2 / 0.5 / 0.8:

| Cut | 20k | 50k |
|---|---|---|
| `r_past`: R layers see only their own frame | +0 / +0 / +1% | +0 / +0 / +1% |
| `r_swap`: R layers read a different clip's past | +1 / +0.4 / +17% | +3 / +1 / +28% |
| `x_past_reg`: X layers can't attend to past registers | +6 / +6 / +5% | +7 / +6 / +4% |
| `x_past_patch`: X layers can't attend to past patches | +14 / +37 / +97% | +22 / +61 / +147% |
| `x_swap`: X layers read a different clip's past | +47 / +174 / +274% | +308 / +585 / +499% |
| `r_swap` + `x_swap` | +44 / +172 / +307% | +530 / +722 / +628% |

- **Same picture as r4:** history flows mostly through the X layers, and the register path matters more at high noise (+28% at u = 0.8) and later in training.
- **Probes at 50k** (best layer, test R²; lags 0 / 1 / 4 / 8 / 16):
  - pose relative to frame t−k: registers 1.00 / 0.81 / 0.83 / 0.75 / 0.48; patches 0.86 / 0.89 / 0.72 / 0.53 / 0.35.
  - 8×8 thumbnail of frame t−k: registers 0.85 / 0.78 / 0.63 / 0.42 / 0.20; patches 0.83 / 0.73 / 0.50 / 0.30 / 0.19.
