# Experiment index

One folder per experiment. Each folder has a README (what, where, command, results, reading). It contains every
log, config, metric and sample except checkpoints, which stay on the GPU instance under `~/runs/<experiment>/`.

| Experiment | Date | Model | What | Key result | Folder |
|---|---|---|---|---|---|
| Stage 1 learning-rate sweep | 2026-12-02/03 | 12 layers, 33M | lr 1e-4 / 2e-4 / 3e-4, 5k steps | 3e-4 best (test loss 0.00069). Does not yet beat the copy-frame baselines at 5k. | [stage1_lr_sweep](stage1_lr_sweep/) |
| Stage 1, seed 0 | 2026-12-03 | 18 layers, 48.7M, standard (9 full cross-frame layers) | 50k steps | Rollout PSNR 21.07 vs copy 17.27; teacher-forced 31.22 vs 21.54; test loss 0.000214. The reference for stage 2. | [stage1_long](stage1_long/) |
| Stage 1, seed 1 | 2026-12-03 | as stage 1 seed 0 | 50k steps | Rollout PSNR 21.36, teacher-forced 31.81, test loss 0.000198. The seed spread is 0.59 dB teacher-forced. | [stage1_long_seed1](stage1_long_seed1/) |
| Stage 2 r2 | 2026-12-03 | 18 layers, 48.7M, 2 of 9 cross-frame layers register-only | 50k steps, seed 0 | Rollout PSNR 20.86 vs copy 17.27; teacher-forced 31.15 vs 21.54. Within the stage-1 seed spread (provisional); equal to r4 within error. | [stage2_r2_long](stage2_r2_long/) |
| Stage 2 r4 | 2026-12-03 | 18 layers, 48.7M, 4 of 9 cross-frame layers register-only | 50k steps, seed 0 | Rollout PSNR 21.07 vs copy 17.27; teacher-forced 30.74 vs 21.54. Slightly behind stage 1 per step, level per unit of compute (provisional). Cutting the register path costs ≤6%. | [stage2_r4_long](stage2_r4_long/) |

Conventions:
- Metrics are on held-out Memory Maze eval trajectories, using EMA weights.
- Generation uses 8 context frames, then 24 frames.
- Every generation number is reported next to the copy-frame baselines.

## Q1 so far: register-only cross-frame layers (50k steps, same 64 eval clips)

| Model | Register-only layers | GFLOPs/frame | Test loss | Rollout PSNR | Teacher-forced PSNR |
|---|---|---|---|---|---|
| Stage 1, seed 0 | 0 of 9 | 5.25 | 0.000214 | 21.07 | 31.22 |
| Stage 1, seed 1 | 0 of 9 | 5.25 | 0.000198 | 21.36 | 31.81 |
| r2 | 2 of 9 | 4.67 | 0.000218 | 20.86 | 31.15 |
| r4 | 4 of 9 | 4.09 | 0.000228 | 21.07 | 30.74 |
| r6, r8, r9, stage 1 without registers | 6, 8, 9 of 9; — | 3.51, 2.94, 2.65; 4.61 | running | | |

Against stage 1 with the same seed, paired over clips:
- **r2:** −0.07 ± 0.05 dB teacher-forced.
- **r4:** −0.48 ± 0.05 dB teacher-forced.
- **Seed spread:** 0.59 dB.

Rollout PSNR separates no model. Details are in each folder's README.

## Data repetition and overfitting check (2026-12-03)
- **Data:** 2,900 training trajectories (one Memory Maze 9×9 archive, about 10% of the official set), each 1,001 frames in its own random maze. That gives 2.9M frames and about 2.8M distinct 32-frame clips.
- **Repetition:** 50k steps × 64 clips = 3.2M clips drawn, so each frame is seen about 35 times, with random clip starts and fresh noise.
- **No overfitting.** The EMA loss on 1,024 training clips and 1,024 held-out clips (held-out trajectories are different mazes), from `train_vs_eval_loss.json` in each folder:

| Model | 10k (train / held-out) | 30k | 50k |
|---|---|---|---|
| Stage 1, seed 0 | 0.000515 / 0.000514 | 0.000269 / 0.000270 | 0.000214 / 0.000215 |
| r4 | 0.000516 / 0.000515 | 0.000280 / 0.000281 | 0.000228 / 0.000228 |

The gap is under 1% throughout, and under 2% at noise 0.2. Data size is not a limit at 50k steps.
