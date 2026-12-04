# Stage 2, r9: all 9 cross-frame layers register-only (50k steps, decay to 70k, continued to 140k)

- **What:** pattern `FRFRFRFRFRFRFRFRFR`. No layer lets patches attend across frames.
  - All history reaches a frame through its 8 registers: the registers attend to past registers in the R layers, and patches read their own frame's registers in the F layers.
  - 48.7M parameters, 2.65 GFLOPs per frame, half of stage 1's 5.25.
- **Training:** lr 3e-4, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps.
  - 1× A100, 0.24 s/step, 3.4 h, 24 GB peak memory.
  - Steps were slower (~0.46 s/step) while diagnostics shared the GPU early on.
- **Where:** tnr-3, `~/runs/stage2_r9_long/lr_0.0003/`.
- **Command:** `python scripts/baseline.py --config configs/stage2_r9.yaml --data ~/memory_maze --out ~/runs/stage2_r9_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit ec6584c, clean tree.
- **Decay extension (50k → 70k):** resumed from the 50k checkpoint, with the learning rate falling linearly from 3e-4 to 0. See [Decay to 70k](#decay-to-70k).
  - `python scripts/baseline.py --config configs/stage2_r9.yaml --data ~/memory_maze --out ~/runs/stage2_r9_long --lrs 3e-4 --steps 70000 --keep-every 10000 --set train.decay_start=50000`, queued by `scripts/extend_after.sh`.
  - Commit 68281f1. 0.24 s/step, 1.4 h.
- **Files:**
  - `lr_0.0003/config.yaml` is the 70k config; `config_until_50000.yaml` is the original one.
  - `log.jsonl` covers both phases. Every step appears once, with a `resumed` event at 50000.
  - `console.log` and `console_decay.log` are the two phases' consoles.
- **Continuation (70k → 140k):** resumed from the decayed 70k checkpoint. The learning rate re-warms 0 → 3e-4 over 2k steps, holds until 120k, then decays linearly to 0 at 140k. See [Continuation to 140k](#continuation-to-140k).
  - `python scripts/baseline.py --config configs/stage2_r9.yaml --data ~/memory_maze --out ~/runs/stage2_r9_long --lrs 3e-4 --steps 140000 --keep-every 20000 --set "train.lr_points=[[70000, 0.0], [72000, 3.0e-4], [120000, 3.0e-4], [140000, 0.0]]" train.decay_start=null "train.early_stop={start: 80000, patience: 5}"`, queued by `scripts/rewarm_after.sh`.
  - Early stopping (EMA validation loss, patience 5 validations) never fired, so no cooldown run was needed. 0.25 s/step, 4.9 h, 24.5 GB peak.
  - `config_until_70000.yaml` is the 70k config; `console_rewarm.log` (and `console_20261203-232336.log`) is the continuation's console. `log.jsonl` has a second `resumed` event at 70000.

## Training health
- No non-finite gradients and no loss spikes.
- The gradient norm was about 4× r8's in the first 3k steps, then normal.
- The EMA validation loss still fell 5.8% over the last 5k steps.

## Full evaluations (64 held-out clips, 8 context → 24 generated frames, 50 DDIM steps, EMA weights)

| Step | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|
| 10k | 0.000519 | 17.78 / 0.567 / 0.304 | 23.03 / 0.105 |
| 20k | 0.000345 | 19.96 / 0.635 / 0.240 | 28.17 / 0.039 |
| 30k | 0.000281 | 20.66 / 0.654 / 0.223 | 29.75 / 0.029 |
| 40k | 0.000245 | 21.37 / 0.681 / 0.210 | 30.72 / 0.024 |
| **50k** | **0.000222** | **21.76 / 0.688 / 0.201** | **31.40 / 0.021** |
| copy baselines | | 17.27 / 0.543 / 0.300 | 21.54 / 0.122 |

## Comparison at 50k (paired over the same 64 clips, mean ± SEM)

| r9 minus | Teacher-forced PSNR | Rollout PSNR | Rollout LPIPS |
|---|---|---|---|
| stage 1, seed 0 | +0.18 ± 0.06 | +0.69 ± 0.24 | −0.013 ± 0.008 |
| stage 1, seed 1 | −0.41 ± 0.06 | +0.40 ± 0.20 | −0.011 ± 0.007 |
| r2 | +0.25 ± 0.06 | +0.90 ± 0.26 | −0.017 ± 0.009 |
| r4 | +0.66 ± 0.06 | +0.69 ± 0.23 | −0.016 ± 0.008 |
| r6 | −0.20 ± 0.05 | | |

- **Removing all patch-level cross-frame attention did not hurt.**
  - **Teacher-forced PSNR** lies between the two stage 1 seeds.
  - **Test loss** (0.000222) is 3.7% above seed 0's and 12% above seed 1's.
  - **Rollout** is the best of all models so far: PSNR 21.76, LPIPS 0.201.
- **Rollout PSNR by generated frame:** 31.75, 30.22, 27.29, 23.91, 20.70, 18.91, 17.68, 16.52 (frames 1, 2, 4, 8, 12, 16, 20, 24). The advantage sits in frames 8–24, where every model is already inventing content.
  - Whether that means less drift or a more conservative style of invention needs a second seed or more clips.

## Decay to 70k
The run was resumed from 50k with the learning rate falling linearly from 3e-4 to 0 at 70k. It had no loss spikes and no non-finite gradients; the logged learning rate follows the schedule exactly.

| Step | Weights | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 50k | EMA | 0.000222 | 21.76 / 0.688 / 0.201 | 31.40 / 0.021 |
| 60k | EMA | 0.000203 | 22.21 / 0.705 / 0.192 | 32.15 / 0.018 |
| 70k | EMA | 0.000187 | 22.69 / 0.724 / 0.189 | 33.01 / 0.016 |
| **70k** | **raw** | **0.000180** | **23.18 / 0.736 / 0.174** | **33.46 / 0.015** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| 60k − 50k (EMA) | +0.75 ± 0.03 | +0.45 ± 0.18 |
| 70k − 60k (EMA) | +0.86 ± 0.04 | +0.47 ± 0.19 |
| 70k − 50k (EMA) | +1.61 ± 0.05 | +0.93 ± 0.24 |
| 70k raw − 70k EMA | +0.45 ± 0.03 | +0.50 ± 0.15 |

- **The decay helped more than anything that separated the models at 50k.** Teacher-forced PSNR rose 1.6 dB; the largest gap between two models at 50k was 0.74 dB.
- **At 70k the raw weights beat the EMA.** The EMA (0.9999, about a 10k-step average) still mixes in weights from early in the decay. Raw validation loss overtook the EMA's at about 65k. The raw weights are 0.45 dB better teacher-forced and 0.5 dB better in rollout. For decayed runs, the raw weights are the final model.
- **The gain sits in the near frames.** Rollout PSNR at generated frames 1 / 8 / 16 / 24: 31.75 / 23.91 / 18.91 / 16.52 at 50k; 33.66 / 24.72 / 19.62 / 16.62 at 70k (EMA); 34.01 / 25.40 / 19.79 / 17.22 at 70k (raw). Far ahead, the model invents unseen content, and training does not change that much.
- **Not converged.** Validation loss per 4k steps (raw / EMA): −4.2 / −4.3% at 40k→44k and −3.1 / −3.7% at 46k→50k under the constant learning rate, then −5 to −8% / −3 to −4% during the decay, and still −4.5 / −3.0% over the last 4k. Teacher-forced PSNR gained more in the second half of the decay than in the first. A longer constant-rate phase, branched from the 50k checkpoint, would likely help.
- **Samples at 70k** (`step0070000_samples.png`, `step0070000_raw_samples.png`) look like those at 50k: the same invented rooms in clips 2 and 3. In clip 4 the rollout now produces red targets of the right color, but they grow far too large.
- **Evaluate raw weights:** `python -m regdit.evaluate ~/runs/stage2_r9_long/lr_0.0003/ckpts/step0070000.pt --data ~/memory_maze/prepared/eval --clips 64 --context 8 --new 24 --steps 50 --batch 32 --save-videos 8 --raw-weights --tag raw`

## Continuation to 140k

Full evaluations on the same 64 clips. Test loss is on 256 clips.

| Step | Weights | Test loss | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 70k | EMA | 0.000187 | 22.69 / 0.724 / 0.189 | 33.01 / 0.016 |
| 70k | raw | 0.000180 | 23.18 / 0.736 / 0.174 | 33.46 / 0.015 |
| 80k | EMA | 0.000185 | 22.96 / 0.730 / 0.180 | 32.79 / 0.016 |
| 100k | EMA | 0.000177 | 22.88 / 0.730 / 0.179 | 33.07 / 0.015 |
| 120k | EMA | 0.000157 | 23.34 / 0.745 / 0.174 | 33.77 / 0.013 |
| 140k | EMA | 0.000137 | 24.31 / 0.773 / 0.167 | 34.86 / 0.012 |
| **140k** | **raw** | **0.000130** | **24.57 / 0.784 / 0.166** | **35.36 / 0.011** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR | LPIPS |
|---|---|---|---|
| 80k − 70k (EMA) | −0.22 ± 0.02 | +0.27 ± 0.18 | −0.01 ± 0.01 |
| 100k − 80k (EMA) | +0.28 ± 0.03 | −0.08 ± 0.13 | −0.00 ± 0.00 |
| 120k − 100k (EMA) | +0.69 ± 0.03 | +0.45 ± 0.20 | −0.01 ± 0.00 |
| 140k − 120k (EMA) | +1.09 ± 0.03 | +0.97 ± 0.28 | −0.01 ± 0.01 |
| 140k − 70k (EMA) | +1.85 ± 0.06 | +1.62 ± 0.25 | −0.02 ± 0.01 |
| **140k raw − 70k raw** | **+1.91 ± 0.06** | **+1.39 ± 0.26** | −0.01 ± 0.01 |
| 140k raw − 140k EMA | +0.50 ± 0.03 | +0.27 ± 0.10 | −0.00 ± 0.00 |

- **Doubling the steps gained 1.9 dB teacher-forced (raw vs raw).** That is more than any gap between models at 70k (largest 1.27 dB), so rankings at a single budget are only a snapshot.
- **The re-warm costs before it pays.** Raw validation loss jumped 23% in the first 4k steps (1.73 → 2.13 ×10⁻⁴), and the EMA at 80k is 0.22 dB below the 70k EMA teacher-forced. The raw validation loss of the decayed 70k model (1.73) was regained only around 110k (1.70).
- **Most of the gain comes from the second decay:** +1.09 dB teacher-forced in 120k → 140k, against +0.75 dB over the 48k constant-rate steps before it. At 3e-4 the loss is dominated by learning-rate noise; the constant phase still improves the model underneath, but that only shows after a decay.
- **Still not converged.** Validation loss per 10k steps at 3e-4: raw −6.3 / −6.2 / −6.1 / −3.0% (80k → 120k), EMA −1.6 / −3.2 / −5.8 / −5.8%. During the decay: −11.8% (120k → 130k), and still −6.6% raw / −3.0% EMA over the last 4k. Both minima are at 140k.
- **Raw weights again beat the EMA after the decay** (+0.50 ± 0.03 dB teacher-forced), as at 70k (+0.45).
- **The gain sits in the near frames.** Rollout PSNR at generated frames 1 / 8 / 16 / 24: 33.66 / 24.72 / 19.62 / 16.62 at 70k (EMA), 36.09 / 27.63 / 20.87 / 17.29 at 140k (raw). Frame 24 moves 0.7 dB; there the model invents unseen content.
- **Samples at 140k** (`step0140000_samples.png`, `step0140000_raw_samples.png`): geometry and camera motion hold for all 24 frames. After the turn in clip 2 the rollout invents a dark red room. In clip 4 the yellow wall is right, but then a salmon room with oversized red targets appears, as at 70k.
- **Evaluate raw weights:** `python -m regdit.evaluate ~/runs/stage2_r9_long/lr_0.0003/ckpts/step0140000.pt --data ~/memory_maze/prepared/eval --clips 64 --context 8 --new 24 --steps 50 --batch 32 --save-videos 8 --raw-weights --tag raw` (run while Q2 shared the GPU).
- **Q2 base:** this 140k checkpoint is frozen as `~/runs/q2/stage2_r9_long_base.pt` and is the starting point of both Q2 arms.

## Samples (`lr_0.0003/eval/step0050000_samples.png`)
- Geometry and camera motion are followed for all 24 frames, as in stage 1.
- **Clip 2:** r9 stays closest to the ground truth (blue walls throughout). The other models add pink, yellow or green objects.
- **Clip 3:** after the yellow wall, r9 invents a large salmon room. The others invent a brown wall with red targets, and the ground truth is a green maze.
- **Clip 1:** after the turn, r9 invents brown walls.
- In the quick evaluations, r9 wrongly recolored a wall at 20k (fixed by 30k). At 30k–40k it moved a pink patch from the frame edge into the middle, as r4 and r6 did.

## Diagnostics (`diagnostics/step50000/`)
r9 has no X layers, so only the R cuts apply. Rise in v-MSE, for noise 0.2 / 0.5 / 0.8:

| Cut | Effect |
|---|---|
| `r_past`: R layers see only their own frame | +10 / +50 / +155% |
| `r_swap`: R layers read a different clip's past | +147 / +385 / +544% |
| `r_skip`: R blocks removed (off-distribution) | +5074 / +5249 / +2518% |

- **All of the model's use of history goes through the registers.** A wrong past through the R layers costs as much as a wrong past through the X layers costs stage 1 (+194 to +540%, `x_swap`).
- **Attention routing:** the R layers send 40–87% of their attention to past registers, the rest to the current frame's registers.
- **Probes** (best layer, test R², lags 0 / 1 / 4 / 8 / 16):
  - pose: registers 0.63 / 0.88 / 0.79 / 0.62 / 0.39; patches 0.84 / 0.39 / 0.38 / 0.33 / 0.29.
  - thumbnail: registers 0.86 / 0.74 / 0.52 / 0.30 / 0.19; patches 0.84 / 0.69 / 0.37 / 0.24 / 0.19.
- **Patches know almost nothing about motion** (pose R² 0.39 at lag 1, against 0.82–0.94 in the other models). They only read their own frame's registers, while the registers hold the motion (0.88).
- **Appearance beyond the window** (lag 16) is at the model-free baseline, as in every model.
