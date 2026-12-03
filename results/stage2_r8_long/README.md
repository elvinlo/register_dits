# Stage 2, r8: 8 of 9 cross-frame layers register-only (50k steps)

- **What:** pattern `FRFRFRFRFXFRFRFRFR`. A single full cross-frame layer (X) sits at layer 10; the other eight cross-frame layers are register-only (R).
  - 48.7M parameters, 2.94 GFLOPs per frame, 56% of stage 1's 5.25.
- **Training:** lr 3e-4, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps. 1× A100, 0.29 s/step, 4.3 h, 28 GB peak memory.
- **Where:** tnr-0, `~/runs/stage2_r8_long/lr_0.0003/`.
- **Command:** `python scripts/baseline.py --config configs/stage2_r8.yaml --data ~/memory_maze --out ~/runs/stage2_r8_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit ec6584c, clean tree.
- **When it started:** after the r6 stability gate (r6 checked stable at 9k).
- **Copy scope:** this folder holds the 50k run only. The log is cut at the 50k `done` event. The decay extension to 70k continues in the same run directory.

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

## Samples (`lr_0.0003/eval/step0050000_samples.png`)
- **Geometry and camera motion** are followed for all 24 frames.
- **r8's inventions match r9's.** In clip 3 both draw the same salmon room, and in clip 2 the same small salmon objects late in the rollout.
  - The two share seed 0 and differ by one layer, and evaluation uses the same sampling noise for every model. So closely related models invent the same unseen content.
  - This is why inventions differ more between the two stage 1 seeds than between related variants.
- **Clip 1:** after the turn, r8 invents dark olive walls; the ground truth is dark blue.

## Diagnostics
Running on the 50k checkpoint (`diagnostics/step50000/`, added when done).
