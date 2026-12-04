# Stage 1 without registers (50k steps, then decayed to 70k)

- **What:** the stage 1 model (pattern `FXFXFXFXFXFXFXFXFX`, every cross-frame layer full) with no register tokens (`model.registers=0`). 48.7M parameters, 4.61 GFLOPs per frame, against 5.25 for stage 1 with 8 registers.
- **Question:** do registers help even when nothing forces information through them?
- **Training:** lr 3e-4, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps. The parameter shapes differ from stage 1 (no register embeddings), so the initialization is not identical to stage 1 seed 0.
  - 1× A100 80 GB, 0.51 s/step, 7.2 h, 53 GB peak memory.
- **Where:** tnr-1, `~/runs/stage1_noreg_long/lr_0.0003/`. Checkpoints stay there.
- **Command:** `python scripts/baseline.py --config configs/stage1_noreg.yaml --data ~/memory_maze --out ~/runs/stage1_noreg_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit ec6584c, clean tree.

## Training health
- No non-finite gradients and no loss spikes.
- Gradient-norm maxima are like stage 1's: two bursts at 5.3k and 6.5k, then below 0.01.
- **Not converged:** the validation loss per 4k steps (raw / EMA) was −4.1 / −4.6% at 40k→44k and −6.0 / −4.0% at 46k→50k.

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps, EMA weights)

| Step | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|
| 10k | 0.000493 | 17.87 / 0.578 / 0.294 | 22.50 / 0.112 |
| 20k | 0.000315 | 19.56 / 0.621 / 0.249 | 28.39 / 0.034 |
| 30k | 0.000259 | 20.32 / 0.645 / 0.226 | 29.85 / 0.026 |
| 40k | 0.000227 | 20.93 / 0.663 / 0.213 | 30.74 / 0.021 |
| **50k** | **0.000204** | **21.36 / 0.679 / 0.205** | **31.52 / 0.018** |
| copy baselines | | 17.27 / 0.543 / 0.300 | 21.54 / 0.122 |

## Comparison at 50k (paired over the same 64 clips, mean ± SEM)

| No registers minus | Teacher-forced PSNR | Rollout PSNR | Rollout LPIPS |
|---|---|---|---|
| stage 1, seed 0 | +0.30 ± 0.05 | +0.29 ± 0.22 | −0.01 ± 0.01 |
| stage 1, seed 1 | −0.29 ± 0.06 | −0.00 ± 0.21 | −0.01 ± 0.01 |
| r2 | +0.37 ± 0.05 | +0.50 ± 0.23 | −0.01 ± 0.01 |
| r8 | −0.44 ± 0.06 | −0.33 ± 0.23 | +0.00 ± 0.01 |
| r9 | +0.12 ± 0.06 | −0.40 ± 0.23 | +0.00 ± 0.01 |

- **Registers do not help stage 1.** Without them, the model lies between the two stage 1 seeds on every measure, and its test loss (0.000204) is between theirs (0.000214 and 0.000198).
- It saves 12% of the compute per frame.
- **For Q1 this means** the register-only models are not just "stage 1 with useful registers". Stage 1 does not need its registers. The R layers create a use for them.

## Decay to 70k
The run was resumed from 50k with the learning rate falling linearly from 3e-4 to 0 at 70k (`scripts/extend_after.sh`, `train.decay_start=50000`; 0.51 s/step, 3.0 h). It had no loss spikes and no non-finite gradients; the logged learning rate follows the schedule exactly, with one resumed event at 50k. Console: `console_decay.log`; the 50k config is kept as `lr_0.0003/config_until_50000.yaml`.

| Step | Weights | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 50k | EMA | 0.000204 | 21.36 / 0.679 / 0.205 | 31.52 / 0.018 |
| 60k | EMA | 0.000185 | 21.79 / 0.691 / 0.200 | 32.30 / 0.016 |
| 70k | EMA | 0.000171 | 22.07 / 0.701 / 0.198 | 33.07 / 0.015 |
| **70k** | **raw** | **0.000164** | **22.26 / 0.706 / 0.196** | **33.48 / 0.014** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| 60k − 50k (EMA) | +0.78 ± 0.03 | +0.43 ± 0.22 |
| 70k − 60k (EMA) | +0.77 ± 0.04 | +0.28 ± 0.17 |
| 70k − 50k (EMA) | +1.55 ± 0.05 | +0.71 ± 0.21 |
| 70k raw − 70k EMA | +0.41 ± 0.03 | +0.19 ± 0.19 |

- **The decay added 1.55 dB teacher-forced PSNR** (all models: +1.53 to +1.63); the raw weights beat the EMA by 0.41 dB.
- **Still no sign that stage 1 needs its registers.** At 70k (all raw, paired; no registers − other):

  | | Teacher-forced PSNR | Rollout PSNR |
  |---|---|---|
  | stage 1, seed 0 | +0.26 ± 0.07 | +0.12 ± 0.23 |
  | stage 1, seed 1 | −0.41 ± 0.07 | −0.31 ± 0.23 |
  | r2 | +0.15 ± 0.06 | −0.08 ± 0.24 |
  | r4 | +0.76 ± 0.05 | +0.13 ± 0.30 |
  | r6 | −0.13 ± 0.06 | −0.40 ± 0.24 |
  | r8 | −0.51 ± 0.07 | −0.96 ± 0.37 |
  | r9 | +0.02 ± 0.08 | −0.93 ± 0.31 |

  It again lies between the two stage 1 seeds (33.22 and 33.89 dB teacher-forced; test loss 0.000164 between 0.000175 and 0.000157), as at 50k, at 12% less compute.
- **Rollout PSNR at generated frames 1 / 8 / 16 / 24:** 50k 31.68 / 23.20 / 18.31 / 16.13; 70k EMA 33.36 / 24.26 / 19.15 / 16.28; 70k raw 33.73 / 24.36 / 19.31 / 16.76.
- **Not converged.** Validation loss per 4k steps (raw / EMA): −4.1 / −4.6% at 40k→44k and −6.0 / −4.0% at 46k→50k under the constant learning rate; −5.5 to −6.4% / −3.6 to −4.0% during the decay, and −5.7 / −3.0% over the last 4k.
- **Samples at 70k** (`step0070000_samples.png`, `step0070000_raw_samples.png`, compared with 50k and with stage 1 seed 0 at 70k):
  - In clip 0 it loses the small blue floor targets that stage 1 seed 0 keeps for 9 generated frames.
  - In clip 3 it keeps the yellow wall to the end (the truth turns green) and grows an oversized red target, as seed 1 and the register-only models do; seed 0 does not.
  - In clip 2 the 70k EMA keeps the unseen far wall light blue, close to the truth, while the raw weights invent a pale green and pink strip. Both draw the large green target in the foreground that seed 0 also invents.

## Samples (`lr_0.0003/eval/step0050000_samples.png`)
Compared side by side with stage 1 seed 0 on the same clips:
- **Geometry and camera motion** are followed for all 24 frames, as in every model.
- **Invented content:** in clip 1 both invent the same maroon room. Elsewhere they diverge: in clip 3, the model without registers recolors the yellow block salmon and invents a blue maze, where stage 1 invents brown walls.
- **Edge content:** in clip 3, the pale green patch at the right edge of the context becomes a large green ball at the bottom of frames 2–3. Stage 1 seed 0 does not do this; r8 and r9 do it too, at 50k and 70k.
- **Small targets** are lost in rollouts, as in stage 1 (clip 0: blue targets).

## Diagnostics (`diagnostics/step50000/`)
With no registers, only the patch cuts apply. Rise in v-MSE, for noise 0.2 / 0.5 / 0.8, next to stage 1 (seed 0 / seed 1):

| Cut | No registers | Stage 1 s0 | Stage 1 s1 |
|---|---|---|---|
| `x_past_patch`: X layers can't attend to past patches | +15 / +55 / +143% | +29 / +63 / +147% | +21 / +63 / +165% |
| `x_swap`: X layers read a different clip's past | +251 / +602 / +636% | +210 / +448 / +476% | +194 / +445 / +540% |
| `x_past_reg`: X layers can't attend to past registers | — | +14 / +12 / +6% | +6 / +4 / +2% |

- **History is used as in stage 1.**
  - Patch queries send 44–80% of their attention to past patches (stage 1: 37–76%).
  - Removing the past costs about as much.
  - A wrong past costs somewhat more (+251–636% against +194–540%).
- **Probes** (best layer, test R², lags 0 / 1 / 4 / 8 / 16):
  - pose from patches: 0.73 / 0.89 / 0.70 / 0.51 / 0.35 (stage 1 seed 0: 0.84 / 0.85 / 0.67 / 0.52 / 0.36).
  - thumbnail from patches: 0.82 / 0.73 / 0.50 / 0.31 / 0.19 (stage 1 seed 0: 0.82 / 0.73 / 0.51 / 0.30 / 0.19).
- **Reading:** the patches hold the same information with or without registers. Stage 1's registers carry little that the patches lack, which fits `x_past_reg` costing only +2–14% in stage 1.
