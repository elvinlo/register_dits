# Experiment index

One folder per experiment. Each folder has a README (what, where, command, results, reading). It contains every
log, config, metric and sample except checkpoints, which stay on the GPU instance under `~/runs/<experiment>/`.

| Experiment | Date | Model | What | Key result | Folder |
|---|---|---|---|---|---|
| Stage 1 learning-rate sweep | 2026-12-02/03 | 12 layers, 33M | lr 1e-4 / 2e-4 / 3e-4, 5k steps | 3e-4 best (test loss 0.00069). Does not yet beat the copy-frame baselines at 5k. | [stage1_lr_sweep](stage1_lr_sweep/) |
| Stage 1, seed 0 | 2026-12-03 | 18 layers, 48.7M, standard (9 full cross-frame layers) | 50k steps | Rollout PSNR 21.07 vs copy 17.27; teacher-forced 31.22 vs 21.54; test loss 0.000214. The reference for stage 2. | [stage1_long](stage1_long/) |
| Stage 2 r2 | 2026-12-03 | 18 layers, 48.7M, 2 of 9 cross-frame layers register-only | 50k steps, seed 0 | Rollout PSNR 20.86 vs copy 17.27; teacher-forced 31.15 vs 21.54. Within the stage-1 seed spread (provisional); equal to r4 within error. | [stage2_r2_long](stage2_r2_long/) |
| Stage 2 r4 | 2026-12-03 | 18 layers, 48.7M, 4 of 9 cross-frame layers register-only | 50k steps, seed 0 | Rollout PSNR 21.07 vs copy 17.27; teacher-forced 30.74 vs 21.54. Slightly behind stage 1 per step, level per unit of compute (provisional). Cutting the register path costs ≤6%. | [stage2_r4_long](stage2_r4_long/) |

Conventions:
- Metrics are on held-out Memory Maze eval trajectories, using EMA weights.
- Generation uses 8 context frames, then 24 frames.
- Every generation number is reported next to the copy-frame baselines.
