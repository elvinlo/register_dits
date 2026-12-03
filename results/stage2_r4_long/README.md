# Stage 2, r4: 4 of 9 cross-frame layers register-only (50k steps)

- **What:** the 18-layer model with pattern `FXFRFXFRFXFRFXFRFX`. Layers 4, 8, 12 and 16 are register-only (R): only the 8 registers per frame attend across frames, and patches skip those blocks. 48.7M parameters, 4.09 GFLOPs per frame, against 5.25 for stage 1 (22% less).
- **Training:** lr 3e-4, AdamW, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps.
  - 1× A100 80 GB, 0.46 s/step, 6.6 h, 44 GB peak memory.
  - Stage 1 takes 0.61 s/step, so r4 is about 25% faster per step.
- **Where:** instance tnr-2, `~/runs/stage2_r4_long/lr_0.0003/`. Checkpoints stay there.
- **Command:** `python scripts/baseline.py --config configs/stage2_r4.yaml --data ~/memory_maze --out ~/runs/stage2_r4_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit 8c9d20f, clean tree (see `lr_0.0003/run_info_0.json`).

## Training health
- No non-finite gradients and no loss spikes.
- The training loss fell at every 5k window. In the last window it still fell 3%, and the EMA validation loss 5%: improvement is slowing, but there is no plateau.

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps, EMA weights)

| Step | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|
| 10k | 0.000508 | 17.60 / 0.566 / 0.311 | 22.36 / 0.115 |
| 20k | 0.000332 | 19.47 / 0.612 / 0.252 | 28.07 / 0.036 |
| 30k | 0.000278 | 20.15 / 0.637 / 0.229 | 29.30 / 0.028 |
| 40k | 0.000248 | 20.73 / 0.660 / 0.220 | 30.08 / 0.024 |
| **50k** | **0.000228** | **21.07 / 0.667 / 0.217** | **30.74 / 0.021** |
| copy baselines | | 17.27 / 0.543 / 0.300 (last context frame) | 21.54 / 0.122 (true previous frame) |

- **Rollout:** at 50k, PSNR is 3.8 dB above repeating the last context frame (SEM 0.42), and LPIPS is 0.08 lower.
- **Teacher-forced:** 9.2 dB above copying the previous true frame.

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
- **Geometry and camera motion:** followed closely through all 24 frames in every clip.
- **Drift appears once the camera reveals new areas** (clips 2 and 4). The rollout invents a corridor that differs from the true one, then stays consistent with its own invention.
- **Small target objects:**
  - **Teacher-forced frames keep them** (the red targets in clip 4, the green ones in clip 3).
  - **Rollouts often lose them, or bring them back with the wrong color or size.** In clip 3 a large green ball appears late; in clip 4 red balls appear in a corridor whose walls are wrong.
  - In the quick evaluations at 20k–50k, a small red target visible in the context was dropped from the first generated frame. That happens even though the frames given as context are real.

## Diagnostics (`diagnostics/step20000/`, `diagnostics/step50000/`)
Plan and definitions: [notes/diagnostics_plan.md](../../notes/diagnostics_plan.md).

Rise in v-MSE when an attention path is cut at inference (256 clips, 16 clean + 16 noisy frames), at noise 0.2 / 0.5 / 0.8:

| Cut | 20k | 50k |
|---|---|---|
| `r_past`: R layers see only their own frame | +0.1 / +0.1 / +0.1% | +0.5 / +0.4 / +0.6% |
| `r_swap`: R layers read a different clip's past | +6 / +3 / +2% | +20 / +9 / +11% |
| `x_past_reg`: X layers can't attend to past registers | +3 / +4 / +6% | +5.5 / +5 / +6% |
| `x_past_patch`: X layers can't attend to past patches | +12 / +33 / +94% | +19 / +52 / +132% |
| `x_swap`: X layers read a different clip's past | +92 / +217 / +296% | +474 / +582 / +474% |
| `r_swap` + `x_swap` | +79 / +204 / +313% | +537 / +603 / +526% |
| `r_skip`: R layers removed (off-distribution) | +1970 / +1520 / +560% | +3953 / +2361 / +730% |

- **History matters more as training goes on.** Wrong history through the X layers cost 2–3× the clean error at 20k and about 6× at 50k.
- **The register path's share grows too, but stays small.**
  - Wrong history through the R layers cost +2–6% at 20k and +9–20% at 50k.
  - Swapping both paths costs about 60 points more than swapping X alone.
  - The X layers still carry most of the history, by roughly 25–50×.
- **`r_past` stays near zero.** Without past registers, the R layers fall back on the current frame's own registers, which hold nearly the same information. Only *wrong* content (`r_swap`) exposes that the R layers use their input.
- **Attention routing:** the R layers send 72–84% of their attention to past-frame registers, so they do read across frames.
- **Probes at 50k** (best layer, test R²; lags 0 / 1 / 4 / 8 / 16 frames):
  - **Pose relative to frame t−k:**
    - registers 0.99 / 0.78 / 0.79 / 0.67 / 0.44;
    - patches 0.78 / 0.82 / 0.71 / 0.54 / 0.35;
    - linear probe on the 8-frame input window: 1.00 / 0.32 / 0.38 / 0.38 / 0.21.
  - **8×8 thumbnail of frame t−k:**
    - registers 0.88 / 0.77 / 0.60 / 0.36 / 0.19;
    - patches 0.83 / 0.73 / 0.49 / 0.26 / 0.19;
    - input window 1.00 / 1.00 / 1.00 / 0.74 / 0.21.
  - **Reading:**
    - Registers summarize the current frame and its recent motion better than patch means do.
    - Nothing about appearance beyond the window survives (k = 16 is at baseline).
    - The pose advantage beyond the window can partly be extrapolated from the agent's constant speed; see the plan's caveats.
