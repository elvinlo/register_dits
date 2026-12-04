# Stage 1: standard model, seed 0 (50k steps, then decayed to 70k)

- **What:** the 18-layer standard model, pattern `FXFXFXFXFXFXFXFXFX` (all 9 cross-frame layers are full causal attention over the last 8 frames), with 8 registers per frame.
  - 48.7M parameters, 5.25 GFLOPs per frame.
  - This is the reference for every stage-2 variant. The second seed is in [stage1_long_seed1](../stage1_long_seed1/).
- **Training:** lr 3e-4, AdamW, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps. 1× A100 80 GB, 0.61 s/step, 8.6 h, 59 GB peak memory.
- **Where:** instance tnr-0, `~/runs/stage1_long/lr_0.0003/`. Checkpoints stay there. The run continues from 70k toward 140k (re-warmed learning rate); `log.jsonl` and `config.yaml` in this folder may already include the start of that continuation. The decay config is `lr_0.0003/config_until_70000.yaml`.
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

## Decay to 70k
The run was resumed from 50k with the learning rate falling linearly from 3e-4 to 0 at 70k (`scripts/extend_after.sh`, `train.decay_start=50000`; 0.62 s/step, 3.5 h). It had no loss spikes and no non-finite gradients; the logged learning rate follows the schedule exactly, with one resumed event at 50k. Console: `console_decay.log`.

| Step | Weights | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 50k | EMA | 0.000214 | 21.07 / 0.668 / 0.215 | 31.22 / 0.020 |
| 60k | EMA | 0.000195 | 21.48 / 0.680 / 0.212 | 31.98 / 0.017 |
| 70k | EMA | 0.000181 | 21.87 / 0.694 / 0.206 | 32.75 / 0.015 |
| **70k** | **raw** | **0.000175** | **22.14 / 0.703 / 0.200** | **33.22 / 0.014** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| 60k − 50k (EMA) | +0.76 ± 0.03 | +0.41 ± 0.14 |
| 70k − 60k (EMA) | +0.77 ± 0.03 | +0.39 ± 0.18 |
| 70k − 50k (EMA) | +1.53 ± 0.04 | +0.80 ± 0.15 |
| 70k raw − 70k EMA | +0.47 ± 0.03 | +0.27 ± 0.10 |

- **The decay added 1.53 dB teacher-forced PSNR** (all models: +1.53 to +1.63). The raw weights beat the EMA by 0.47 dB teacher-forced and, for once, also on rollouts (+0.27 ± 0.10).
- **Seed spread at 70k:** seed 1 − seed 0 is +0.67 ± 0.08 dB teacher-forced and +0.42 ± 0.21 dB rollout (raw), against +0.59 ± 0.05 and +0.29 ± 0.19 at 50k. The decay keeps the two seeds as far apart as before.
- **Against the register-only models at 70k (all raw, paired; seed 0 − other):**

  | | Teacher-forced PSNR | Rollout PSNR |
  |---|---|---|
  | vs r2 | −0.11 ± 0.06 | −0.20 ± 0.19 |
  | vs r4 | +0.50 ± 0.06 | +0.01 ± 0.27 |
  | vs r6 | −0.38 ± 0.07 | −0.52 ± 0.26 |
  | vs r8 | −0.77 ± 0.07 | −1.08 ± 0.31 |
  | vs r9 | −0.24 ± 0.07 | −1.05 ± 0.27 |

  Seed 0 sits below every register-only model except r4. The two stage 1 seeds bracket r2, r6 and r9; r8 is above both and r4 below both.
- **Rollout PSNR at generated frames 1 / 8 / 16 / 24:** 50k 31.78 / 22.79 / 18.10 / 15.51; 70k EMA 33.74 / 23.76 / 18.87 / 15.85; 70k raw 34.11 / 24.06 / 19.33 / 16.28.
- **Not converged.** Validation loss per 4k steps (raw / EMA): −3.0 / −4.1% at 40k→44k and −2.5 / −3.7% at 46k→50k under the constant learning rate; −5.4 to −6.9% / −3.4 to −3.9% during the decay, and −4.9 / −2.8% over the last 4k. Teacher-forced PSNR gained the same in both halves of the decay (+0.76, +0.77).
- **Samples at 70k** (`step0070000_samples.png`, `step0070000_raw_samples.png`, compared with 50k and with seed 1 at 70k):
  - In clip 0 both 70k weights keep the small blue targets on the floor for the first 9 generated frames, which 50k and seed 1 lose; they then invent an orange patch at the left of the far wall.
  - In clip 3 seed 0 at 70k draws only small red targets in the distance, as in the truth, and the raw weights end on a green wall close to the true one. Seed 1, r2, r4, r8 and r9 instead grow an oversized red target there.
  - In clip 2 both 70k weights invent a large green target in the foreground in generated frames 2–6, and a salmon strip at the end. In clip 1 every checkpoint invents dark-red side walls, as for all other models.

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
