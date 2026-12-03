# Stage 2, r6: 6 of 9 cross-frame layers register-only (50k steps, then decay to 70k)

- **What:** pattern `FXFRFRFRFXFRFRFRFX`. Only layers 2, 10 and 18 are full cross-frame attention (X); the other six cross-frame layers are register-only (R).
  - 48.7M parameters, 3.51 GFLOPs per frame, against 5.25 for stage 1 (33% less).
- **Training:** lr 3e-4, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps. 1× A100, 0.39 s/step, 5.5 h, 36 GB peak memory.
- **Where:** tnr-2, `~/runs/stage2_r6_long/lr_0.0003/`.
- **Command:** `python scripts/baseline.py --config configs/stage2_r6.yaml --data ~/memory_maze --out ~/runs/stage2_r6_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit ec6584c, clean tree.
- **Decay extension (50k → 70k):** resumed from the 50k checkpoint, with the learning rate falling linearly from 3e-4 to 0. See [Decay to 70k](#decay-to-70k).
  - `python scripts/baseline.py --config configs/stage2_r6.yaml --data ~/memory_maze --out ~/runs/stage2_r6_long --lrs 3e-4 --steps 70000 --keep-every 10000 --set train.decay_start=50000`, queued by `scripts/extend_after.sh`.
  - Commit 68281f1. 0.44 s/step, 2.4 h. It was slower than the 50k run while diagnostics shared the GPU.
- **Files:**
  - `lr_0.0003/config.yaml` is the 70k config; `config_until_50000.yaml` is the original one.
  - `log.jsonl` covers both phases. Every step appears once, with a `resumed` event at 50000.
  - `console.log` and `console_decay.log` are the two phases' consoles.

## Training health
- No non-finite gradients and no loss spikes.
- The EMA validation loss still fell 5.8% over the last 5k steps.

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps, EMA weights)

| Step | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|
| 10k | 0.000538 | 17.76 / 0.570 / 0.302 | 22.01 / 0.123 |
| 20k | 0.000342 | 19.69 / 0.625 / 0.244 | 27.90 / 0.038 |
| 30k | 0.000277 | 20.52 / 0.645 / 0.223 | 29.63 / 0.027 |
| 40k | 0.000241 | 21.09 / 0.667 / 0.213 | 30.79 / 0.022 |
| **50k** | **0.000218** | **21.44 / 0.680 / 0.212** | **31.60 / 0.019** |
| copy baselines | | 17.27 / 0.543 / 0.300 | 21.54 / 0.122 |

## Comparison at 50k (paired over the same 64 clips, mean ± SEM)

| r6 minus | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| stage 1, seed 0 | +0.38 ± 0.06 | +0.37 ± 0.19 |
| stage 1, seed 1 | −0.21 ± 0.07 | +0.08 ± 0.20 |
| r2 | +0.45 ± 0.07 | +0.58 ± 0.27 |
| r4 | +0.86 ± 0.06 | +0.37 ± 0.25 |

- **r6 lies between the two stage 1 seeds** on teacher-forced PSNR, and above both on rollout PSNR (not significant).
- **It is better than r4 and r2,** which have fewer register-only layers. More register-only layers did not cost quality here.
- **Its test loss (0.000218) equals r2's,** and is 2% above stage 1 seed 0.
- **Validation loss:** the gap to stage 1 seed 0 narrowed from +6.7% at 20k to +2.7% at 44k.

## Decay to 70k
The run was resumed from 50k with the learning rate falling linearly from 3e-4 to 0 at 70k. It had no loss spikes and no non-finite gradients; the logged learning rate follows the schedule exactly.

| Step | Weights | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 50k | EMA | 0.000218 | 21.44 / 0.680 / 0.212 | 31.60 / 0.019 |
| 60k | EMA | 0.000198 | 21.87 / 0.697 / 0.203 | 32.38 / 0.017 |
| 70k | EMA | 0.000183 | 22.48 / 0.721 / 0.190 | 33.20 / 0.015 |
| **70k** | **raw** | **0.000177** | **22.66 / 0.725 / 0.191** | **33.61 / 0.014** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| 60k − 50k (EMA) | +0.77 ± 0.03 | +0.43 ± 0.16 |
| 70k − 60k (EMA) | +0.82 ± 0.04 | +0.60 ± 0.15 |
| 70k − 50k (EMA) | +1.59 ± 0.05 | +1.04 ± 0.20 |
| 70k raw − 70k EMA | +0.41 ± 0.03 | +0.19 ± 0.14 |

- **The decay added 1.59 dB teacher-forced PSNR**, as for r8 (+1.55) and r9 (+1.61).
- **At 70k the raw weights beat the EMA** by 0.41 dB teacher-forced. Rollout gains 0.19 ± 0.14 dB, which is within the error.
- **Against r8 and r9 at 70k (all raw, paired):**
  - r8: teacher-forced −0.38 ± 0.07 dB, rollout −0.56 ± 0.34 dB.
  - r9: teacher-forced +0.15 ± 0.07 dB, rollout −0.52 ± 0.25 dB.
  - At 50k (EMA) the gaps were −0.36 to r8 and +0.20 to r9, so the decay leaves the ranking unchanged.
- **The gain sits in the near frames.** Rollout PSNR at generated frames 1 / 8 / 16 / 24: 50k 31.88 / 23.22 / 18.56 / 15.91; 70k EMA 33.65 / 24.28 / 19.21 / 16.96; 70k raw 34.20 / 24.69 / 19.13 / 16.95.
- **Not converged.** Validation loss per 4k steps (raw / EMA): −3.8 / −4.6% at 40k→44k and −2.4 / −3.8% at 46k→50k under the constant learning rate; −5 to −7.5% / −3.5 to −4.0% during the decay, and still −5.3 / −3.0% over the last 4k. Teacher-forced PSNR gained slightly more in the second half of the decay (+0.82) than in the first (+0.77).
- **Samples at 70k** (`step0070000_samples.png`, `step0070000_raw_samples.png`):
  - In clip 2, r6 invents a dark blue room, closer to the true dark teal than its 50k invention.
  - In clip 4, it invents brown and yellow walls without the oversized red targets that r8 and r9 draw.
  - In clip 1, the dark-red wall at the left frame edge is redrawn as a small red patch near the centre in generated frames 4–5. This is the edge-content misplacement seen before in r4, r6 and r9.

## Samples (`lr_0.0003/eval/step0050000_samples.png`)
- They look like the other models: geometry and camera motion are followed for 24 frames, and newly revealed regions are invented.
- **Clip 1:** after the turn, r6 keeps the dark blue walls, like stage 1 seed 1. Seed 0, r2 and r4 invent dark red walls.
- **Small targets and edge content:** in quick evaluations at 20k–40k, r6 recolored a wall in clip 2 (fixed by 30k). In clip 3 it moved a pink patch from the frame edge into the middle; see the results index.

## Diagnostics (`diagnostics/step50000/`)
Rise in v-MSE when an attention path is cut at inference (256 clips), for noise 0.2 / 0.5 / 0.8:

| Cut | r6 | r4, for comparison |
|---|---|---|
| `r_past`: R layers see only their own frame | +10 / +32 / +59% | +0.5 / +0.4 / +0.6% |
| `r_swap`: R layers read a different clip's past | **+136 / +273 / +394%** | +20 / +9 / +11% |
| `x_past_reg`: X layers can't attend to past registers | +1.6 / +1.8 / +1.6% | +5.5 / +5 / +6% |
| `x_past_patch`: X layers can't attend to past patches | +22 / +77 / +147% | +19 / +52 / +132% |
| `x_swap`: X layers read a different clip's past | +176 / +460 / +474% | +474 / +582 / +474% |
| `r_swap` + `x_swap` | +271 / +634 / +786% | +537 / +603 / +526% |

- **With 6 register-only layers, the register path really carries history.**
  - In r4, giving the R layers a wrong past cost 9–20%. In r6 it costs 136–394%, comparable to the X path.
  - Even removing past registers outright (`r_past`) now costs 10–59%, where in r4 it cost under 1%.
  - So between 4 and 6 register-only layers, the model switches from mostly ignoring the register path to relying on it.
- **Attention routing:** the R layers send 70–97% of their attention to past registers, except layer 11 at 32–35%.
- **Probes** (best layer, test R², lags 0 / 1 / 4 / 8 / 16):
  - pose: registers 0.93 / 0.82 / 0.81 / 0.68 / 0.44; patches 0.65 / 0.94 / 0.72 / 0.50 / 0.33.
  - thumbnail: registers 0.88 / 0.79 / 0.53 / 0.35 / 0.19; patches 0.83 / 0.74 / 0.47 / 0.26 / 0.19.
