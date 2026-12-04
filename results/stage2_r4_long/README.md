# Stage 2, r4: 4 of 9 cross-frame layers register-only (50k steps, then decayed to 70k)

- **What:** the 18-layer model with pattern `FXFRFXFRFXFRFXFRFX`. Layers 4, 8, 12 and 16 are register-only (R): only the 8 registers per frame attend across frames, and patches skip those blocks. 48.7M parameters, 4.09 GFLOPs per frame, against 5.25 for stage 1 (22% less).
- **Training:** lr 3e-4, AdamW, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps.
  - 1× A100 80 GB, 0.46 s/step, 6.6 h, 44 GB peak memory.
  - Stage 1 takes 0.61 s/step, so r4 is about 25% faster per step.
- **Where:** instance tnr-2, `~/runs/stage2_r4_long/lr_0.0003/`, until 70k. The run directory (with `last.pt` at 70k) was then copied to tnr-1 for the continuation to 140k, which moved to tnr-3 at 85k; see [Continuation to 140k](#continuation-to-140k). Checkpoints stay on the instances (80k on tnr-1, 100k–140k on tnr-3).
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

## Decay to 70k
The run was resumed from 50k with the learning rate falling linearly from 3e-4 to 0 at 70k (`scripts/extend_after.sh`, `train.decay_start=50000`; 0.50 s/step, 2.8 h). It had no loss spikes and no non-finite gradients; the logged learning rate follows the schedule exactly, with one resumed event at 50k. Console: `console_decay.log`; the 50k config is kept as `lr_0.0003/config_until_50000.yaml`.

| Step | Weights | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 50k | EMA | 0.000228 | 21.07 / 0.667 / 0.217 | 30.74 / 0.021 |
| 60k | EMA | 0.000209 | 21.74 / 0.689 / 0.198 | 31.51 / 0.018 |
| 70k | EMA | 0.000195 | 21.96 / 0.696 / 0.200 | 32.27 / 0.016 |
| **70k** | **raw** | **0.000190** | **22.13 / 0.703 / 0.198** | **32.72 / 0.015** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| 60k − 50k (EMA) | +0.77 ± 0.04 | +0.67 ± 0.16 |
| 70k − 60k (EMA) | +0.76 ± 0.03 | +0.22 ± 0.16 |
| 70k − 50k (EMA) | +1.53 ± 0.05 | +0.89 ± 0.19 |
| 70k raw − 70k EMA | +0.45 ± 0.03 | +0.17 ± 0.16 |

- **The decay added 1.53 dB teacher-forced PSNR**, slightly less than the other models (+1.55 to +1.63).
- **At 70k the raw weights beat the EMA** by 0.45 dB teacher-forced; rollout +0.17 ± 0.16 is within the error.
- **r4 is the weakest model at 70k.** Paired, all raw (r4 − other):

  | | Teacher-forced PSNR | Rollout PSNR |
  |---|---|---|
  | vs stage 1 seed 1 | −1.17 ± 0.07 | −0.43 ± 0.28 |
  | vs r6 | −0.89 ± 0.06 | −0.53 ± 0.29 |
  | vs r8 | −1.27 ± 0.06 | −1.09 ± 0.32 |
  | vs r9 | −0.74 ± 0.08 | −1.05 ± 0.30 |

  At 50k (EMA) the teacher-forced gaps were already −0.86 to r6, −1.22 to r8 and −0.66 to r9, so the decay preserves them. Every teacher-forced gap exceeds the 0.59 dB seed spread of stage 1, yet r4 sits between r2 and r6, which were both better at 50k and still are at 70k (r2 +0.61 ± 0.06 dB, r6 +0.89 ± 0.06 dB). With one seed per pattern this cannot be separated from a bad seed; it does not form a trend in the number of register-only layers.
- **Rollout PSNR at generated frames 1 / 8 / 16 / 24:** 50k 31.03 / 23.10 / 18.35 / 15.59; 70k EMA 32.86 / 23.91 / 19.15 / 16.33; 70k raw 33.31 / 23.83 / 19.40 / 16.07.
- **Not converged.** Validation loss per 4k steps (raw / EMA): −3.6 / −3.7% at 40k→44k and −2.0 / −3.5% at 46k→50k under the constant learning rate; −3.7 to −8.0% / −3.2 to −3.4% during the decay, and −4.7 / −2.5% over the last 4k. Teacher-forced PSNR gained as much in the second half of the decay (+0.76) as in the first (+0.77).
- **Samples at 70k** (`step0070000_samples.png`, `step0070000_raw_samples.png`, compared with 50k and with r6 at 70k):
  - In clip 0, both 70k weights draw a blue strip on the far pink wall from generated frame 3 on; the truth has small blue targets on the floor in front of it. r6 keeps the wall clean.
  - In clip 3, r4 keeps the yellow wall for longer than at 50k (as stage 1 seed 1 does), then invents a brown wall and an oversized red target; r6 invents the brown wall without the target.
  - In clip 1, r4 invents dark-red side walls (as stage 1 seed 1 does at 70k); r6 keeps them blue. In clip 2, every r4 checkpoint invents a salmon strip and a large green target where the truth is a light-blue wall with small green targets.

## Continuation to 140k

- **Schedule:** resumed from the decayed 70k checkpoint. The learning rate re-warms 0 → 3e-4 over 2k steps, holds until 120k, then decays linearly to 0 at 140k. 0.45 s/step, 44 GB peak.
- **History** (all in `console_rewarm.log`; `log.jsonl` has `resumed` events at 70000, 75000 and 85000):
  - Started on tnr-1 by `scripts/rewarm_after.sh`.
  - Restarted at 75k with `train.early_stop={start: 80000, patience: 5, metric: either}`, the switch made for every continuation after r6's EMA scare.
  - Paused at 85k (05:39 UTC) to free tnr-1 for r9's run toward convergence, at the user's request. Resumed on tnr-3 from the 85k checkpoint at 07:49 UTC.
  - The pause meant the 80k checkpoint stayed on tnr-1 and missed its full evaluation; it was evaluated later on tnr-0 (`console_eval80k_tnr0.log`).
  - Early stopping never fired, so no cooldown was needed (`console_cool.log`). `console_raw.log` is the raw-weight evaluation at 140k.
- **Training health:** no non-finite gradients and no loss spikes.

Full evaluations on the same 64 clips. Test loss is on 256 clips.

| Step | Weights | Test loss | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 70k | EMA | 0.000195 | 21.96 / 0.696 / 0.200 | 32.27 / 0.016 |
| 70k | raw | 0.000190 | 22.13 / 0.703 / 0.198 | 32.72 / 0.015 |
| 80k | EMA | 0.000193 | 21.76 / 0.691 / 0.205 | 32.17 / 0.017 |
| 100k | EMA | 0.000189 | 22.06 / 0.704 / 0.187 | 32.29 / 0.016 |
| 120k | EMA | 0.000165 | 22.96 / 0.735 / 0.179 | 33.20 / 0.014 |
| 140k | EMA | 0.000140 | 23.58 / 0.750 / 0.178 | 34.44 / 0.012 |
| **140k** | **raw** | **0.000131** | **23.66 / 0.759 / 0.178** | **35.05 / 0.011** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR | LPIPS |
|---|---|---|---|
| 80k − 70k (EMA) | −0.10 ± 0.03 | −0.20 ± 0.15 | +0.01 ± 0.00 |
| 100k − 80k (EMA) | +0.12 ± 0.05 | +0.30 ± 0.19 | −0.02 ± 0.01 |
| 120k − 100k (EMA) | +0.91 ± 0.04 | +0.91 ± 0.18 | −0.01 ± 0.00 |
| 140k − 120k (EMA) | +1.24 ± 0.04 | +0.62 ± 0.21 | −0.00 ± 0.01 |
| 140k − 70k (EMA) | +2.18 ± 0.07 | +1.62 ± 0.29 | −0.02 ± 0.01 |
| **140k raw − 70k raw** | **+2.33 ± 0.07** | **+1.53 ± 0.23** | −0.02 ± 0.01 |
| 140k raw − 140k EMA | +0.60 ± 0.03 | +0.08 ± 0.15 | +0.00 ± 0.00 |

- **r4 gained as much as stage 1** from the continuation: +2.33 dB teacher-forced, against +2.29 for stage 1 and +1.90 / +1.91 for r6 / r9. Most of it came in the second decay (+1.24 dB in 120k → 140k).
- **It is still the weakest of the four at 140k** (raw, paired; r4 − other):

  | | Teacher-forced PSNR | Rollout PSNR | At 70k: teacher-forced / rollout |
  |---|---|---|---|
  | stage 1 | −0.46 ± 0.06 | −0.34 ± 0.25 | −0.50 ± 0.06 / −0.01 ± 0.27 |
  | r6 | −0.46 ± 0.06 | −0.67 ± 0.26 | −0.89 ± 0.06 / −0.53 ± 0.29 |
  | r9 | −0.32 ± 0.06 | −0.91 ± 0.29 | −0.74 ± 0.08 / −1.05 ± 0.30 |

  - Against stage 1 the teacher-forced gap is unchanged (−0.50 → −0.46 dB). Against r6 and r9 it halved, because r4 gained more.
  - Test loss: r4 0.000131, against stage 1 0.000122, r6 0.000126, r9 0.000130.
  - So the ranking is not monotonic in the number of register-only layers: 4 of 9 is worst, 6 of 9 and 0 of 9 are level, 9 of 9 is close behind. With one seed per pattern, and seed spread of 0.67 dB at 70k for stage 1, this ordering is not reliable.
- **Still not converged.** Validation loss per 10k steps (raw / EMA) at 3e-4: −6.9 / −1.6% (80k → 90k), −5.0 / −0.3%, −5.2 / −4.5%, −5.3 / −8.4% (110k → 120k). During the decay: −15.3 / −8.1% (120k → 130k), and still −5.4 / −3.3% over the last 4k. Both minima are at 140k. The re-warm first cost 18% raw validation loss (1.80 → 2.13 ×10⁻⁴ in 4k steps).
- **Raw weights beat the EMA after the decay** on teacher-forced PSNR (+0.60 ± 0.03 dB), but not on rollouts (+0.08 ± 0.15).
- **Rollout PSNR at generated frames 1 / 8 / 16 / 24:** 70k (raw) 32.86 / 23.91 / 19.15 / 16.33; 140k (EMA) 35.03 / 26.09 / 20.17 / 16.71; 140k (raw) 35.76 / 26.23 / 19.95 / 16.63.
- **Samples at 140k** (`step0140000_samples.png`, `step0140000_raw_samples.png`): geometry and camera motion hold for all 24 frames.
  - Clip 0: the dark-red wall at the left frame edge lingers for the first generated frames, and the small blue floor targets are lost.
  - Clip 1: after the turn it invents dark-red walls, as every model does.
  - Clip 3: after the yellow wall it invents salmon and brown walls with small red targets, not the oversized ones other models draw.
- **Evaluate raw weights:** `python -m regdit.evaluate ~/runs/stage2_r4_long/lr_0.0003/ckpts/step0140000.pt --data ~/memory_maze/prepared/eval --clips 64 --context 8 --new 24 --steps 50 --batch 32 --save-videos 8 --raw-weights --tag raw` (on tnr-3)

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
