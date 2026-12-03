# Stage 2, r8: 8 of 9 cross-frame layers register-only (50k steps, then decay to 70k)

- **What:** pattern `FRFRFRFRFXFRFRFRFR`. A single full cross-frame layer (X) sits at layer 10; the other eight cross-frame layers are register-only (R).
  - 48.7M parameters, 2.94 GFLOPs per frame, 56% of stage 1's 5.25.
- **Training:** lr 3e-4, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps. 1× A100, 0.29 s/step, 4.3 h, 28 GB peak memory.
- **Where:** tnr-0, `~/runs/stage2_r8_long/lr_0.0003/`.
- **Command:** `python scripts/baseline.py --config configs/stage2_r8.yaml --data ~/memory_maze --out ~/runs/stage2_r8_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit ec6584c, clean tree.
- **When it started:** after the r6 stability gate (r6 checked stable at 9k).
- **Decay extension (50k → 70k):** resumed from the 50k checkpoint, with the learning rate falling linearly from 3e-4 to 0. See [Decay to 70k](#decay-to-70k).
  - `python scripts/baseline.py --config configs/stage2_r8.yaml --data ~/memory_maze --out ~/runs/stage2_r8_long --lrs 3e-4 --steps 70000 --keep-every 10000 --set train.decay_start=50000`, queued by `scripts/extend_after.sh`.
  - Commit 68281f1. 0.30 s/step, 1.7 h.
- **Files:**
  - `lr_0.0003/config.yaml` is the 70k config; `config_until_50000.yaml` is the original one.
  - `log.jsonl` covers both phases. Every step appears once, with a `resumed` event at 50000.
  - `console.log` and `console_decay.log` are the two phases' consoles.

## Training health
- No non-finite gradients and no loss spikes.
- The EMA validation loss still fell 3.8% over the last 4–5k steps.

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps, EMA weights)

| Step | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|
| 10k | 0.000504 | 17.96 / 0.578 / 0.293 | 23.38 / 0.097 |
| 20k | 0.000326 | 20.21 / 0.643 / 0.230 | 28.75 / 0.034 |
| 30k | 0.000264 | 21.01 / 0.665 / 0.212 | 30.41 / 0.025 |
| 40k | 0.000231 | 21.28 / 0.675 / 0.209 | 31.35 / 0.021 |
| **50k** | **0.000209** | **21.69 / 0.686 / 0.203** | **31.96 / 0.018** |
| copy baselines | | 17.27 / 0.543 / 0.300 | 21.54 / 0.122 |

## Comparison at 50k (paired over the same 64 clips, mean ± SEM)

| r8 minus | Teacher-forced PSNR | Rollout PSNR | Rollout LPIPS |
|---|---|---|---|
| stage 1, seed 0 | +0.74 ± 0.06 | +0.62 ± 0.25 | −0.012 ± 0.008 |
| stage 1, seed 1 | +0.15 ± 0.07 | +0.33 ± 0.19 | −0.009 ± 0.007 |
| r2 | +0.81 ± 0.07 | +0.83 ± 0.26 | −0.015 ± 0.010 |
| r4 | +1.22 ± 0.06 | +0.62 ± 0.20 | −0.014 ± 0.008 |
| r6 | +0.36 ± 0.06 | +0.25 ± 0.25 | −0.010 ± 0.008 |
| r9 | +0.56 ± 0.06 | −0.07 ± 0.24 | +0.002 ± 0.008 |

- **r8 is the best model at 50k.**
  - Its teacher-forced PSNR is above both stage 1 seeds.
  - Its test loss (0.000209) lies between the two seeds (0.000198 and 0.000214).
  - Its rollout ties r9's.
- **It has been ahead of stage 1 seed 0 at every evaluation from 10k on.**
- **One full cross-frame layer is enough** to recover the 0.5 dB of teacher-forced PSNR that r9 gives up.

## Decay to 70k
The run was resumed from 50k with the learning rate falling linearly from 3e-4 to 0 at 70k. It had no loss spikes and no non-finite gradients; the logged learning rate follows the schedule exactly.

| Step | Weights | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 50k | EMA | 0.000209 | 21.69 / 0.686 / 0.203 | 31.96 / 0.018 |
| 60k | EMA | 0.000190 | 22.31 / 0.711 / 0.191 | 32.68 / 0.016 |
| 70k | EMA | 0.000174 | 22.82 / 0.725 / 0.180 | 33.51 / 0.014 |
| **70k** | **raw** | **0.000168** | **23.22 / 0.739 / 0.178** | **33.99 / 0.013** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| 60k − 50k (EMA) | +0.72 ± 0.02 | +0.62 ± 0.19 |
| 70k − 60k (EMA) | +0.83 ± 0.04 | +0.50 ± 0.18 |
| 70k − 50k (EMA) | +1.55 ± 0.05 | +1.12 ± 0.26 |
| 70k raw − 70k EMA | +0.48 ± 0.03 | +0.41 ± 0.15 |

- **The decay added 1.55 dB teacher-forced PSNR**, as for r9 (+1.61) and r6 (+1.59).
- **At 70k the raw weights beat the EMA** by 0.48 dB teacher-forced and 0.41 dB rollout. The EMA (about a 10k-step average) still mixes in weights from early in the decay.
- **Against r9 at 70k (both raw, paired):** teacher-forced +0.53 ± 0.06 dB, rollout +0.04 ± 0.31 dB. At 50k (EMA) r8 led r9 by 0.56 dB teacher-forced, so the decay leaves the gap unchanged. r8 is the best model so far on teacher-forced PSNR; rollout does not separate the two.
- **The gain sits in the near frames.** Rollout PSNR at generated frames 1 / 8 / 16 / 24: 50k 32.60 / 23.67 / 18.65 / 16.10; 70k EMA 34.42 / 25.08 / 19.52 / 16.65; 70k raw 34.74 / 25.76 / 19.89 / 16.96.
- **Not converged.** Validation loss per 4k steps (raw / EMA): −3.6 / −4.2% at 40k→44k and −2.3 / −3.8% at 46k→50k under the constant learning rate; −5 to −7% / −3.6 to −4.0% during the decay, and still −5.6 / −3.1% over the last 4k. Teacher-forced PSNR gained more in the second half of the decay (+0.83) than in the first (+0.72).
- **Samples at 70k** (`step0070000_samples.png`, `step0070000_raw_samples.png`):
  - Geometry and camera motion are followed as before.
  - In clip 4, r8 now invents the same brown wall and oversized red targets as r9 at 70k. At 50k it invented a large salmon room.
  - In clip 2, it invents a maroon room where it showed dark green at 50k. The ground truth is dark teal.

## Samples (`lr_0.0003/eval/step0050000_samples.png`)
- **Geometry and camera motion** are followed for all 24 frames.
- **r8's inventions match r9's.** In clip 3 both draw the same salmon room, and in clip 2 the same small salmon objects late in the rollout.
  - The two share seed 0 and differ by one layer, and evaluation uses the same sampling noise for every model. So closely related models invent the same unseen content.
  - This is why inventions differ more between the two stage 1 seeds than between related variants.
- **Clip 1:** after the turn, r8 invents dark olive walls; the ground truth is dark blue.

## Diagnostics (`diagnostics/step50000/`)
r8 keeps one X layer (layer 10), so both paths can be cut. Rise in v-MSE, for noise 0.2 / 0.5 / 0.8:

| Cut | Effect |
|---|---|
| `r_past`: R layers see only their own frame | +12 / +47 / +117% |
| `r_swap`: R layers read a different clip's past | +200 / +330 / +427% |
| `x_past_reg`: the X layer can't attend to past registers | +3 / +5 / +3% |
| `x_past_patch`: the X layer can't attend to past patches | +11 / +40 / +85% |
| `x_swap`: the X layer reads a different clip's past | +113 / +523 / +485% |
| `r_swap` + `x_swap` | +236 / +489 / +622% |
| `r_skip`: R blocks removed (off-distribution) | +6035 / +5654 / +2178% |

- **Both paths carry history, and the register path is at least as large as in r6 and r9.**
  - A wrong past through the R layers costs +200–427%; in r6 it costs +136–394%, and in r9 +147–544%.
  - A wrong past through the single X layer costs about as much (+113–523%).
  - In r2 and r4, by contrast, `r_swap` is only +1–28%.
- **The single X layer reads mostly patches:** 43–60% of its attention goes to past patches and 9–13% to past registers.
- **The R layers** send 34–87% of their attention to past registers. Layer 14 is lowest, at 34–39%.
- **Probes** (best layer, test R², lags 0 / 1 / 4 / 8 / 16; lag 0 is the absolute pose, an input):
  - pose: registers 0.45 / 0.95 / 0.80 / 0.62 / 0.40; patches 0.59 / 0.91 / 0.68 / 0.48 / 0.30.
  - thumbnail: registers 0.85 / 0.74 / 0.48 / 0.29 / 0.19; patches 0.83 / 0.69 / 0.36 / 0.24 / 0.19.
- **One X layer restores the patches' knowledge of motion:** pose R² at lag 1 is 0.91 in the patches, against 0.39 in r9, which has no X layer.
- **The registers hold recent motion best of all models** (0.95 at lag 1), but encode the absolute pose poorly (0.45, against 0.99–1.00 in r2 and r4).
- **Appearance beyond the window** (lag 16) is at the model-free baseline, as in every model.
