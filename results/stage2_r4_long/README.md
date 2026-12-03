# Stage 2, r4: 4 of 9 cross-frame layers register-only (50k steps)

- **What:** the 18-layer model with pattern `FXFRFXFRFXFRFXFRFX`. Layers 4, 8, 12 and 16 are register-only (R): only the 8 registers per frame attend across frames, and patches skip those blocks. 48.7M parameters, 4.09 GFLOPs per frame (stage 1: 4.61).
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

## Comparison with stage 1 at matched steps (provisional)
Stage 1 (two seeds) and r2 were still training at the time of writing. This section will be redone with their full evaluations.

- **EMA validation loss (64 fixed clips):**

| Step | Stage 1, seed 0 | Stage 1, seed 1 | r2 | r4 |
|---|---|---|---|---|
| 20k | 0.00031 | 0.00031 | 0.00032 | 0.00032 |
| 30k | 0.00026 | 0.00025 | 0.00026 | 0.00027 |
| 40k | 0.00023 | 0.00021 | 0.00023 | 0.00024 |

- **Quick evaluations at 40k** (16 clips × 8 frames, 25 steps), rollout / teacher-forced PSNR:

| Stage 1, seed 0 | Stage 1, seed 1 | r2 | r4 |
|---|---|---|---|
| 25.67 / 30.17 | 26.05 / 30.73 | 25.18 / 30.23 | 25.54 / 29.79 |

- **Reading:**
  - Per step, r4 trails stage 1 slightly: 4–14% higher validation loss at 40k, against a seed spread of about 9%.
  - Per unit of compute, they are about level. r4's 50k steps take as long as about 38k stage-1 steps, where stage 1's validation loss is about 0.00023, the same as r4 at 50k (0.00022).

## Samples (`lr_0.0003/eval/step0050000_samples.png`; rows per clip: ground truth, rollout, teacher-forced)
- **Geometry and camera motion:** followed closely through all 24 frames in every clip.
- **Drift appears once the camera reveals new areas** (clips 2 and 4). The rollout invents a corridor that differs from the true one, then stays consistent with its own invention.
- **Small target objects:**
  - **Teacher-forced frames keep them** (the red targets in clip 4, the green ones in clip 3).
  - **Rollouts often lose them, or bring them back with the wrong color or size.** In clip 3 a large green ball appears late; in clip 4 red balls appear in a corridor whose walls are wrong.
  - In the quick evaluations at 20k–50k, a small red target visible in the context was dropped from the first generated frame. That happens even though the frames given as context are real.

## Diagnostics (`diagnostics/step20000/`; final checkpoint pending in `diagnostics/step50000/`)
Plan and definitions: [notes/diagnostics_plan.md](../../notes/diagnostics_plan.md).

Rise in v-MSE when an attention path is cut at inference (256 clips, 16 clean + 16 noisy frames), at noise 0.2 / 0.5 / 0.8:
- **R layers can't see earlier frames (`r_past`):** +0.1 / +0.1 / +0.1%.
- **R layers read a different clip's past (`r_swap`):** +6 / +3 / +2%.
- **X layers read a different clip's past (`x_swap`):** +92 / +217 / +296%.
- **R layers removed (`r_skip`):** +1970 / +1520 / +560%. This is far off-distribution: it shows the blocks are needed, not which of their roles matters.

What this says:
- The R layers do attend across frames: 72–84% of their attention goes to past-frame registers.
- But history reaches the model almost entirely through the X layers' patch-to-patch attention.
- The register path's cross-frame content is a minor channel while X layers exist.
