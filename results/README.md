# Experiment index

One folder per experiment. Each folder has a README (what, where, command, results, reading). It contains every
log, config, metric and sample except checkpoints, which stay on the GPU instance under `~/runs/<experiment>/`.

| Experiment | Date | Model | What | Key result | Folder |
|---|---|---|---|---|---|
| Stage 1 learning-rate sweep | 2026-12-02/03 | 12 layers, 33M | lr 1e-4 / 2e-4 / 3e-4, 5k steps | 3e-4 best (test loss 0.00069). Does not yet beat the copy-frame baselines at 5k. | [stage1_lr_sweep](stage1_lr_sweep/) |

Conventions:
- Metrics are on held-out Memory Maze eval trajectories, using EMA weights.
- Generation uses 8 context frames, then 24 frames.
- Every generation number is reported next to the copy-frame baselines.
