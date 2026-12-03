# Stage 1: standard model, seed 1 (50k steps, then decayed to 70k)

- **What:** identical to [stage1_long](../stage1_long/) (pattern `FXFXFXFXFXFXFXFXFX`, 8 registers per frame, 48.7M parameters, 5.25 GFLOPs per frame), except for `train.seed=1`. The seed changes the initialization, the data order and the noise.
- **Training:** 1× A100 80 GB, 0.62 s/step, 8.7 h, 59 GB peak memory. The decay to 70k took 3.5 h more (0.63 s/step).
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

## Decay to 70k
The run was resumed from 50k with the learning rate falling linearly from 3e-4 to 0 at 70k (`scripts/extend_after.sh`, `train.decay_start=50000`). It had no loss spikes and no non-finite gradients; the logged learning rate follows the schedule exactly. Console: `console_decay.log`; the 50k config is kept as `lr_0.0003/config_until_50000.yaml`.

| Step | Weights | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 50k | EMA | 0.000198 | 21.36 / 0.670 / 0.212 | 31.81 / 0.018 |
| 60k | EMA | 0.000178 | 21.97 / 0.694 / 0.197 | 32.66 / 0.016 |
| 70k | EMA | 0.000164 | 22.59 / 0.714 / 0.184 | 33.44 / 0.014 |
| **70k** | **raw** | **0.000157** | **22.56 / 0.719 / 0.189** | **33.89 / 0.013** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| 60k − 50k (EMA) | +0.86 ± 0.04 | +0.61 ± 0.16 |
| 70k − 60k (EMA) | +0.77 ± 0.03 | +0.62 ± 0.22 |
| 70k − 50k (EMA) | +1.63 ± 0.05 | +1.23 ± 0.23 |
| 70k raw − 70k EMA | +0.45 ± 0.04 | −0.02 ± 0.21 |

- **The decay added 1.63 dB teacher-forced PSNR**, in line with r6 (+1.59), r8 (+1.55) and r9 (+1.61).
- **At 70k the raw weights beat the EMA** by 0.45 dB teacher-forced and 4% in test loss; rollout PSNR is unchanged (−0.02 ± 0.21).
- **Against the register-only models at 70k (all raw, paired; positive = seed 1 better):**

  | | Teacher-forced PSNR | Rollout PSNR |
  |---|---|---|
  | vs r6 | +0.28 ± 0.07 | −0.10 ± 0.25 |
  | vs r8 | −0.10 ± 0.08 | −0.66 ± 0.33 |
  | vs r9 | +0.43 ± 0.07 | −0.62 ± 0.28 |

  The teacher-forced gaps are below the 0.59 dB seed spread measured at 50k, and on rollouts r8 and r9 are ahead. At this budget the standard model and the register-only models are comparable.
- **Rollout PSNR at generated frames 1 / 8 / 16 / 24:** 50k 32.19 / 22.99 / 18.39 / 16.22; 70k EMA 34.16 / 24.77 / 19.72 / 16.25; 70k raw 34.25 / 24.80 / 19.48 / 16.40. As for the other models, the gain sits in the near frames.
- **Not converged.** Validation loss per 4k steps (raw / EMA): −5.1 / −4.7% at 40k→44k and −3.6 / −4.0% at 46k→50k under the constant learning rate; −5.4 to −6.4% / −3.9 to −4.4% during the decay, and still −6.2 / −2.9% over the last 4k. Teacher-forced PSNR gained nearly as much in the second half of the decay (+0.77) as in the first (+0.86).
- **Samples at 70k** (`step0070000_samples.png`, `step0070000_raw_samples.png`, compared with 50k):
  - In clip 3 the yellow wall is kept for longer (generated frames 9–13 match the truth, where 50k turned it salmon), but later both 70k weights invent a brown wall and an oversized red target, as r8 and r9 do; the truth has green walls with small red targets.
  - In clip 1, 70k invents dark-red side walls where the truth is dark teal; 50k kept the walls blue.
  - In clip 2 every checkpoint invents the unseen far wall (50k yellow, 70k salmon and red); the truth is light blue with green targets.
  - In clip 0, the 70k EMA draws a pale green patch where the truth has an orange strip; the raw weights draw a faint blue-green blob instead.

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
