# Experiment index

One folder per experiment. Each folder has a README (what, where, command, results, reading). It contains every
log, config, metric and sample except checkpoints, which stay on the GPU instance under `~/runs/<experiment>/`.

| Experiment | Date | Model | What | Key result | Folder |
|---|---|---|---|---|---|
| Stage 1 learning-rate sweep | 2026-12-02/03 | 12 layers, 33M | lr 1e-4 / 2e-4 / 3e-4, 5k steps | 3e-4 best (test loss 0.00069). Does not yet beat the copy-frame baselines at 5k. | [stage1_lr_sweep](stage1_lr_sweep/) |
| Stage 1, seed 0 | 2026-12-03 | 18 layers, 48.7M, standard (9 full cross-frame layers) | 50k steps, decayed to 70k, continued to 140k | Rollout PSNR 21.07 vs copy 17.27; teacher-forced 31.22 vs 21.54; test loss 0.000214. The reference for stage 2. Decayed to 70k (raw): 22.14 / 33.22 / 0.000175; the seed spread stays at 0.67 dB teacher-forced. 140k (raw): 24.00 / 35.51 / 0.000122, +2.29 dB teacher-forced over 70k (more than r6 and r9); level with r6 teacher-forced; not converged. | [stage1_long](stage1_long/) |
| Stage 1, seed 1 | 2026-12-03 | as stage 1 seed 0 | 50k steps, decayed to 70k | 50k: rollout PSNR 21.36, teacher-forced 31.81, test loss 0.000198; the seed spread is 0.59 dB teacher-forced. 70k (raw): 22.56 / 33.89 / 0.000157, within 0.45 dB teacher-forced of r6, r8 and r9. | [stage1_long_seed1](stage1_long_seed1/) |
| Stage 2 r2 | 2026-12-03 | 18 layers, 48.7M, 2 of 9 cross-frame layers register-only | 50k steps, seed 0 | Rollout PSNR 20.86, teacher-forced 31.15, test loss 0.000218. Teacher-forced −0.07 ± 0.05 dB vs stage 1 seed 0. Decayed to 70k (raw): 22.34 / 33.33 / 0.000172, within 0.6 dB teacher-forced of stage 1 seed 1, r6, r8 and r9. | [stage2_r2_long](stage2_r2_long/) |
| Stage 2 r4 | 2026-12-03 | 18 layers, 48.7M, 4 of 9 cross-frame layers register-only | 50k steps, seed 0, decayed to 70k, continued to 140k | Rollout PSNR 21.07 vs copy 17.27; teacher-forced 30.74 vs 21.54. Teacher-forced −0.48 ± 0.05 dB vs stage 1 seed 0, within the seed spread. Cutting the register path costs ≤20%. Decayed to 70k (raw): 22.13 / 32.72, the weakest model there (−0.74 to −1.27 dB teacher-forced vs r6, r8, r9 and stage 1 seed 1). 140k (raw): 23.66 / 35.05 / 0.000131, +2.33 dB teacher-forced over 70k; still the weakest of the four continued models (−0.32 to −0.46 dB teacher-forced); not converged. | [stage2_r4_long](stage2_r4_long/) |
| Stage 2 r6 | 2026-12-03 | 18 layers, 48.7M, 6 of 9 register-only | 50k steps, seed 0, decayed to 70k, continued to 140k | Rollout PSNR 21.44, teacher-forced 31.60, test loss 0.000218. Between the two stage 1 seeds. 140k (raw): 24.33 / 35.51 / 0.000126, +1.90 dB teacher-forced over 70k; level with r9; not converged. | [stage2_r6_long](stage2_r6_long/) |
| Stage 2 r8 | 2026-12-03 | 18 layers, 48.7M, 8 of 9 register-only (one full cross-frame layer) | 50k steps, seed 0 | Best at 50k: teacher-forced 31.96 (above both stage 1 seeds), rollout 21.69, test loss 0.000209, at 56% of stage 1's compute. | [stage2_r8_long](stage2_r8_long/) |
| Stage 2 r9 | 2026-12-03 | 18 layers, 48.7M, all 9 register-only (no patch attention across frames) | 50k steps, seed 0, decayed to 70k, continued to 140k | Rollout PSNR 21.76 (best so far), teacher-forced 31.40, test loss 0.000222, at half of stage 1's compute. 70k (raw): 23.18 / 33.46 / 0.000180. 140k (raw): 24.57 / 35.36 / 0.000130, +1.91 dB teacher-forced over 70k; not converged. Its 140k checkpoint is the Q2 base. | [stage2_r9_long](stage2_r9_long/) |
| Stage 2 r9 toward convergence | 2026-12-04 | r9 from its decayed 140k checkpoint | 100k more steps at lr 1e-4 (hold to 220k, decay to 0 at 240k) | 240k (raw): rollout 24.88, teacher-forced 36.47 (+1.11 ± 0.04 dB over 140k), test loss 0.000108. Teacher-forced gains shrank to +0.14 dB per 20k and the EMA validation loss fell 1.0–1.8% per 10k at 1e-4: near convergence, not converged. Rollout PSNR flat. The Q2 base. | [stage2_r9_conv](stage2_r9_conv/) |
| Stage 1 without registers | 2026-12-03 | 18 layers, 48.7M, standard pattern, 0 registers | 50k steps, seed 0, decayed to 70k | Rollout PSNR 21.36, teacher-forced 31.52, test loss 0.000204: between the two stage 1 seeds, so stage 1 does not need its registers. 4.61 GFLOPs per frame. Decayed to 70k (raw): 22.26 / 33.48 / 0.000164, again between the two seeds. | [stage1_noreg_long](stage1_noreg_long/) |
| Q2: register memory | 2026-12-04 | r9 toward convergence (240k), fine-tuned on 128-frame clips with R layers seeing the registers of the last 16 frames vs the last 8. Preliminary: r9 at 140k, all earlier registers vs the last 8, 10k steps | 25k steps per arm, seed 0 | **No sign of register memory.** Targets t ≥ 65: the 16-frame arm is within about 1% v-MSE of the 8-frame control everywhere, including revisits beyond the 8-frame reach (64+: +0.9 / +0.4 / +0.8% at noise 0.2 / 0.5 / 0.8). Difference-in-differences (64+ − first visits): +0.1 ± 0.3 points at noise 0.2. Fully adapted: validation loss level by 10k. The arm does read registers 9–16 frames back (cutting them at inference costs 1–4%), but no more on far revisits than on first visits: general context, not view memory. Diagnostics agree: its last R layer sends half its attention 8–15 frames back, equally on revisits and first visits; probes find nothing extra stored beyond 32 frames; swapping all history 64+ frames back for another clip's changes its error by under 0.05% (the 8-frame control: bit-identical). The preliminary run ('all', 10k steps) agreed. | [q2_register_memory](q2_register_memory/) |

Conventions:
- Metrics are on held-out Memory Maze eval trajectories, using EMA weights.
- Generation uses 8 context frames, then 24 frames.
- Every generation number is reported next to the copy-frame baselines.

## Q1 so far: register-only cross-frame layers (same 64 eval clips)

50k columns use EMA weights at the end of the constant learning rate. The 70k column is after the linear decay to 0, with raw weights (better than the EMA after a decay; see r9's README), as test loss / rollout PSNR / teacher-forced PSNR.

| Model | Register-only layers | GFLOPs/frame | Test loss | Rollout PSNR / LPIPS | Teacher-forced PSNR | 70k, decayed (raw) |
|---|---|---|---|---|---|---|
| Stage 1, seed 0 | 0 of 9 | 5.25 | 0.000214 | 21.07 / 0.215 | 31.22 | 0.000175 / 22.14 / 33.22 |
| Stage 1, seed 1 | 0 of 9 | 5.25 | 0.000198 | 21.36 / 0.212 | 31.81 | 0.000157 / 22.56 / 33.89 |
| r2 | 2 of 9 | 4.67 | 0.000218 | 20.86 / 0.218 | 31.15 | 0.000172 / 22.34 / 33.33 |
| r4 | 4 of 9 | 4.09 | 0.000228 | 21.07 / 0.217 | 30.74 | 0.000190 / 22.13 / 32.72 |
| r6 | 6 of 9 | 3.51 | 0.000218 | 21.44 / 0.212 | 31.60 | 0.000177 / 22.66 / 33.61 |
| r8 | 8 of 9 | 2.94 | 0.000209 | 21.69 / 0.203 | 31.96 | 0.000168 / 23.22 / 33.99 |
| r9 | 9 of 9 | 2.65 | 0.000222 | 21.76 / 0.201 | 31.40 | 0.000180 / 23.18 / 33.46 |
| Stage 1 without registers | 0 of 9, no registers | 4.61 | 0.000204 | 21.36 / 0.205 | 31.52 | 0.000164 / 22.26 / 33.48 |

Paired teacher-forced PSNR against stage 1 seed 0 (mean ± SEM over clips):

| Model | Difference |
|---|---|
| r2 | −0.07 ± 0.05 |
| r4 | −0.48 ± 0.05 |
| r6 | +0.38 ± 0.06 |
| r8 | +0.74 ± 0.06 |
| r9 | +0.18 ± 0.06 |
| Stage 1 seed 1 (seed spread) | +0.59 ± 0.05 |
| Stage 1 without registers | +0.30 ± 0.05 |

- **No breaking point up to 9 of 9.** Every variant lies within, or near, the spread of the two stage 1 seeds.
  - That holds even r9, where history reaches a frame only through its 8 registers.
  - The differences between variants do not follow the number of register-only layers. With one seed per variant, they cannot be ranked.
- **The register path is used once it has enough layers.** Feeding the R layers another clip's past costs little in r2 and r4 (+1 to +28%), but +136 to +394% in r6, +200 to +427% in r8 and +147 to +544% in r9. In r9 that is as much as the X path costs stage 1. In r8 the single X layer carries about as much as the registers (`x_swap` +113 to +523%). Between 4 and 6 register-only layers, the model switches from mostly bypassing the registers to relying on them, and quality does not suffer.
- **Stage 1 does not need its registers.** Without them, it lies between the two stage 1 seeds (teacher-forced +0.30 ± 0.05 dB vs seed 0) at 12% less compute. The same holds at 70k (33.48 dB teacher-forced, between the seeds' 33.22 and 33.89). The register path in r6–r9 is therefore a route the R layers create, not one stage 1 was already using.
- **At 70k (decayed, raw weights) the two stage 1 seeds (33.22 and 33.89 dB teacher-forced) bracket r2 (33.33), r6 (33.61) and r9 (33.46); r8 (33.99) is above both and r4 (32.72) below both.** The seed spread grows slightly with the decay (+0.67 ± 0.08 dB, from +0.59). On rollouts r8 and r9 lead stage 1 seed 0 by about 1 dB (±0.3). Register-only cross-frame layers cost nothing measurable at this budget, down to r9 at half the FLOPs.
- **r4 is the one outlier at 70k:** 0.74–1.27 dB teacher-forced below r6, r8, r9 and stage 1 seed 1 (0.50 below seed 0), about the same gaps as at 50k. r2 and r6 on either side of it are not worse (at 70k r2 is +0.61 ± 0.06 dB above r4), so with one seed per pattern this looks like a bad seed rather than a trend in the number of register-only layers.
- **Rollout PSNR** cannot tell any model apart. r9's +0.69 ± 0.24 over seed 0 is the largest difference.
- **Edge content:** in quick evaluations at 30k–40k, r4, r6 and r9 moved a pink patch seen at the frame edge into the middle of the frame (clip 3); stage 1 did not. This is one clip only.
- **Next:** stage 1 seed 0, r4, r6 and r9 are continued 70k → 140k (re-warm to 3e-4, hold to 120k, decay to 0 at 140k). The 140k checkpoints are a second equal-step comparison; see below.
- **Not converged (r9, the first to finish):** under the constant learning rate the validation loss still fell about 4% per 4k steps at 50k, and the decay gained 1.6 dB teacher-forced PSNR (EMA) — more than any gap between models at 50k. Stage 1 seed 1 behaves the same (+1.63 dB from the decay; validation loss still −2.9% (EMA) over the last 4k). Continuations 70k → 140k (re-warmed learning rate, early stopping) are running for stage 1 seed 0, r4, r6 and r9.

### Q1 at 140k (continued and decayed again; raw weights)

Same 64 clips, after the second decay to 0.

| Model | GFLOPs/frame | Test loss | Rollout PSNR / LPIPS | Teacher-forced PSNR | Teacher-forced gain over its own 70k (raw, paired) |
|---|---|---|---|---|---|
| Stage 1, seed 0 | 5.25 | 0.000122 | 24.00 / 0.174 | 35.51 | +2.29 ± 0.08 |
| r4 | 4.09 | 0.000131 | 23.66 / 0.178 | 35.05 | +2.33 ± 0.07 |
| r6 | 3.51 | 0.000126 | 24.33 / 0.169 | 35.51 | +1.90 ± 0.06 |
| r9 | 2.65 | 0.000130 | 24.57 / 0.166 | 35.36 | +1.91 ± 0.06 |

- **Stage 1 has caught up.** It gained more from 70k (+2.29 dB) than r6 and r9 (+1.9 dB). Raw, paired, other − stage 1: r6 teacher-forced −0.00 ± 0.08 dB, rollout +0.33 ± 0.30; r9 teacher-forced −0.14 ± 0.07, rollout +0.58 ± 0.28 (at 70k: r6 +0.38 / +0.52, r9 +0.24 / +1.05). So the register-only models' 70k lead was partly a matter of where each run was on its curve. At 140k the patterns are within about 0.1–0.6 dB of each other, and r9 matches stage 1 at half its FLOPs per step, though its rollout lead is only 2 SEM. See [stage 1's README](stage1_long/#continuation-to-140k).
- **r4 is still the weakest** (raw, paired, r4 − other, teacher-forced / rollout): stage 1 −0.46 ± 0.06 / −0.34 ± 0.25 dB, r6 −0.46 ± 0.06 / −0.67 ± 0.26, r9 −0.32 ± 0.06 / −0.91 ± 0.29. It gained as much as stage 1 from 70k (+2.33 dB). The order (stage 1 ≈ r6 > r9 > r4 on teacher-forced PSNR; r9 > r6 > stage 1 > r4 on rollouts) is not monotonic in the number of register-only layers and spans about 0.5 dB, less than the 0.67 dB between the two stage 1 seeds at 70k. See [r4's README](stage2_r4_long/#continuation-to-140k).
- **Overall at 140k:** all four patterns are within about half a dB teacher-forced, and making every cross-frame layer register-only (r9) costs at most 0.14 dB teacher-forced while halving the cross-frame FLOPs; on rollouts r9 is the best of the four.
- **r6 and r9 at 140k are indistinguishable** (r6 − r9, raw, paired: teacher-forced +0.14 ± 0.07 dB, rollout −0.24 ± 0.34 dB), and both gained 1.9 dB from 70k.
- **r9 gained 1.9 dB teacher-forced from 70k to 140k.** That is more than any gap between models at 70k, so the 70k ranking is a snapshot of models that are still improving fast.
- **Most of r9's gain came in the second decay** (+1.09 dB in 120k → 140k, against +0.75 dB over the 48k constant-rate steps before it), and its validation loss was still falling 6.6% (raw) over the last 4k steps. See [r9's README](stage2_r9_long/#continuation-to-140k).
- **Caveats for every comparison here:** no model is converged; one seed per pattern (the two stage 1 seeds differ by 0.67 dB at 70k); and the comparisons are step-matched, not compute-matched (r9 uses half of stage 1's FLOPs per step). Only decayed checkpoints with raw weights are compared.

## Data repetition and overfitting check (2026-12-03)
- **Data:** 2,900 training trajectories (one Memory Maze 9×9 archive, about 10% of the official set), each 1,001 frames in its own random maze. That gives 2.9M frames and about 2.8M distinct 32-frame clips.
- **Repetition:** 50k steps × 64 clips = 3.2M clips drawn, so each frame is seen about 35 times, with random clip starts and fresh noise.
- **No overfitting.** The EMA loss on 1,024 training clips and 1,024 held-out clips (held-out trajectories are different mazes), from `train_vs_eval_loss.json` in each folder:

| Model | 10k (train / held-out) | 30k | 50k |
|---|---|---|---|
| Stage 1, seed 0 | 0.000515 / 0.000514 | 0.000269 / 0.000270 | 0.000214 / 0.000215 |
| r4 | 0.000516 / 0.000515 | 0.000280 / 0.000281 | 0.000228 / 0.000228 |

The gap is under 1% throughout, and under 2% at noise 0.2. Data size is not a limit at 50k steps.
