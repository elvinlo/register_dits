# Stage 2 r9 trained toward convergence (140k → 240k): the Q2 base

- **What:** r9 (`FRFRFRFRFRFRFRFRFR`: all 9 cross-frame layers are register-only; 48.7M parameters, 2.65 GFLOPs per frame) continued from its decayed 140k checkpoint ([stage2_r9_long](../stage2_r9_long/)) for another 100k steps.
- **Why:** the first Q2 fine-tune started from r9 at 140k, which was still improving. The "window" control arm then improved by about 2% just from the extra training, which confounds the comparison. From a base near convergence, the control arm should barely move, so any difference between the arms comes from the register window. The user chose to pause r4 for a while and spend tnr-1 on this run.
- **Schedule:** the learning rate re-warms 0 → 1e-4 over 2k steps (a third of the earlier 3e-4), holds until 220k, then decays linearly to 0 at 240k. Batch 64 × 32 frames, EMA 0.9999.
  - Early stopping from 160k with `metric: either`: stop only when neither the raw nor the EMA validation loss improves for 5 validations. It never fired.
  - tnr-1, 0.24 s/step, 6.7 h.
- **Command** (`~/runs/r9_conv_launch.sh` on tnr-1; the run folder is a copy of r9's at 140k):
  `python scripts/baseline.py --config configs/stage2_r9.yaml --data ~/memory_maze --out ~/runs/stage2_r9_conv --lrs 3e-4 --steps 240000 --keep-every 20000 --set "train.lr_points=[[140000, 0.0], [142000, 1.0e-4], [220000, 1.0e-4], [240000, 0.0]]" "train.early_stop={start: 160000, patience: 5, metric: either}" "train.decay_start=null"`
- **Files:** `lr_0.0003/` holds the log (all 240k steps), configs and evaluations. Checkpoints stay on tnr-1; the 240k checkpoint was also copied to tnr-0 for the raw-weight evaluation. Consoles:
  - `console_rewarm.log`: training and the EMA evaluations.
  - `console_cool.log`: no cooldown needed.
  - `console_raw_tnr0.log`: the raw-weight evaluation at 240k.
- **Training health:** no non-finite gradients and no loss spikes.

## Validation loss (64 clips of 32 frames, ×10⁻⁴)

| Steps | Raw | EMA |
|---|---|---|
| 140k → 150k | 1.228 → 1.320 (+7.5%) | 1.287 → 1.233 (−4.2%) |
| 150k → 160k | 1.320 → 1.265 (−4.2%) | 1.233 → 1.199 (−2.8%) |
| 160k → 170k | 1.265 → 1.242 (−1.8%) | 1.199 → 1.169 (−2.5%) |
| 170k → 180k | 1.242 → 1.231 (−0.9%) | 1.169 → 1.141 (−2.4%) |
| 180k → 190k | 1.231 → 1.244 (+1.0%) | 1.141 → 1.130 (−1.0%) |
| 190k → 200k | 1.244 → 1.232 (−1.0%) | 1.130 → 1.110 (−1.8%) |
| 200k → 210k | 1.232 → 1.205 (−2.2%) | 1.110 → 1.095 (−1.3%) |
| 210k → 220k | 1.205 → 1.194 (−0.9%) | 1.095 → 1.080 (−1.4%) |
| 220k → 230k (decay) | 1.194 → 1.123 (−6.0%) | 1.080 → 1.066 (−1.3%) |
| 230k → 240k (decay) | 1.123 → 1.030 (−8.3%) | 1.066 → 1.048 (−1.7%) |

- **Near convergence, not converged.** At 1e-4 the raw loss moved by −2.2 to +1.0% per 10k from 170k on, and the EMA loss fell 1.0–1.8% per 10k. Under 3e-4 (70k → 120k) both fell 4–8% per 10k.
- **The decay still paid:** −14% raw over the last 20k. Raw validation loss at 240k is 16% below its decayed 140k value (1.030 vs 1.228).

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps; test loss on 256 clips)

| Step | Weights | Test loss | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 140k (r9_long) | EMA | 0.000137 | 24.31 / 0.773 / 0.167 | 34.86 / 0.012 |
| 140k (r9_long) | raw | 0.000130 | 24.57 / 0.784 / 0.166 | 35.36 / 0.011 |
| 160k | EMA | 0.000127 | 24.49 / 0.780 / 0.168 | 35.27 / 0.011 |
| 180k | EMA | 0.000122 | 24.67 / 0.785 / 0.166 | 35.56 / 0.011 |
| 200k | EMA | 0.000118 | 24.83 / 0.789 / 0.164 | 35.74 / 0.010 |
| 220k | EMA | 0.000115 | 24.54 / 0.782 / 0.171 | 35.88 / 0.010 |
| 240k | EMA | 0.000110 | 24.64 / 0.787 / 0.168 | 36.24 / 0.010 |
| **240k** | **raw** | **0.000108** | **24.88 / 0.791 / 0.165** | **36.47 / 0.009** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR | LPIPS |
|---|---|---|---|
| 160k − 140k (EMA) | +0.41 ± 0.03 | +0.18 ± 0.13 | +0.00 ± 0.00 |
| 180k − 160k (EMA) | +0.29 ± 0.03 | +0.18 ± 0.07 | −0.00 ± 0.00 |
| 200k − 180k (EMA) | +0.18 ± 0.02 | +0.16 ± 0.09 | −0.00 ± 0.00 |
| 220k − 200k (EMA) | +0.14 ± 0.03 | −0.29 ± 0.21 | +0.01 ± 0.00 |
| 240k − 220k (EMA) | +0.36 ± 0.03 | +0.10 ± 0.17 | −0.00 ± 0.00 |
| **240k raw − 140k raw** | **+1.11 ± 0.04** | **+0.31 ± 0.28** | −0.00 ± 0.01 |
| 240k raw − 240k EMA | +0.23 ± 0.02 | +0.24 ± 0.10 | −0.00 ± 0.00 |

- **Teacher-forced gains shrink step by step:** +0.41, +0.29, +0.18, +0.14 dB per 20k at the constant learning rate, then +0.36 dB in the decay. In total, +1.11 dB over r9 at 140k, against +1.91 dB for the 70k → 140k continuation at 3e-4.
- **Rollout PSNR has flattened.** It is +0.31 ± 0.28 dB over 140k, within the error. Rollout quality over 24 frames is limited by inventing unseen regions, which a better one-step model does not fix.
- **The gap between raw and EMA weights is smaller** (+0.23 dB teacher-forced, against +0.55 at 140k), as expected at a lower learning rate.
- **Against stage 1 seed 0 at 140k** (raw, paired; r9 240k − stage 1 140k): teacher-forced +0.97 ± 0.07 dB, rollout +0.89 ± 0.28 dB. This is not a fair comparison: r9 has had 100k more steps. It only shows that r9 keeps improving past where the 140k comparison stops.
- **Rollout PSNR at generated frames 1 / 8 / 16 / 24 (raw):** 140k 36.09 / 27.63 / 20.87 / 17.29; 240k 37.10 / 27.77 / 21.31 / 17.69. The gain sits in the first frame.
- **Samples at 240k** (`step0240000_samples.png`, `step0240000_raw_samples.png`): sharp, and geometry and camera motion hold for all 24 frames.
  - Clip 1: after the turn it invents dark-red walls, as every model does.
  - Clip 3: after the yellow wall it invents a yellow-walled room with red targets that grow too large.
- **Evaluate raw weights:** `python -m regdit.evaluate ~/runs/stage2_r9_conv/lr_0.0003/ckpts/step0240000.pt --data ~/memory_maze/prepared/eval --clips 64 --context 8 --new 24 --steps 50 --batch 32 --save-videos 8 --raw-weights --tag raw`

## Use as the Q2 base
The raw 240k weights (`~/runs/stage2_r9_conv/lr_0.0003/last.pt`, copied to `~/runs/q2/stage2_r9_conv_base.pt` on tnr-1 and tnr-2) are the base of the main Q2 experiment; see [q2_register_memory](../q2_register_memory/).
