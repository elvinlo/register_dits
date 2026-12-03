# Stage 2, r6: 6 of 9 cross-frame layers register-only (50k steps)

- **What:** pattern `FXFRFRFRFXFRFRFRFX`. Only layers 2, 10 and 18 are full cross-frame attention (X); the other six cross-frame layers are register-only (R).
  - 48.7M parameters, 3.51 GFLOPs per frame, against 5.25 for stage 1 (33% less).
- **Training:** lr 3e-4, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps. 1× A100, 0.39 s/step, 5.5 h, 36 GB peak memory.
- **Where:** tnr-2, `~/runs/stage2_r6_long/lr_0.0003/`.
- **Command:** `python scripts/baseline.py --config configs/stage2_r6.yaml --data ~/memory_maze --out ~/runs/stage2_r6_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit ec6584c, clean tree.
- **Copy scope:** this folder holds the 50k run only. The log is cut at the 50k `done` event, and `config.yaml` is the 50k config. The decay extension to 70k continues in the same run directory.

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
