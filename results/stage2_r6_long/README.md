# Stage 2, r6: 6 of 9 cross-frame layers register-only (50k steps, decay to 70k, continued to 140k)

- **What:** pattern `FXFRFRFRFXFRFRFRFX`. Only layers 2, 10 and 18 are full cross-frame attention (X); the other six cross-frame layers are register-only (R).
  - 48.7M parameters, 3.51 GFLOPs per frame, against 5.25 for stage 1 (33% less).
- **Training:** lr 3e-4, batch 64 × 32 frames, EMA 0.9999, seed 0, 50k steps. 1× A100, 0.39 s/step, 5.5 h, 36 GB peak memory.
- **Where:** tnr-2, `~/runs/stage2_r6_long/lr_0.0003/`.
- **Command:** `python scripts/baseline.py --config configs/stage2_r6.yaml --data ~/memory_maze --out ~/runs/stage2_r6_long --lrs 3e-4 --steps 50000 --keep-every 10000`
- **Code:** commit ec6584c, clean tree.
- **Decay extension (50k → 70k):** resumed from the 50k checkpoint, with the learning rate falling linearly from 3e-4 to 0. See [Decay to 70k](#decay-to-70k).
  - `python scripts/baseline.py --config configs/stage2_r6.yaml --data ~/memory_maze --out ~/runs/stage2_r6_long --lrs 3e-4 --steps 70000 --keep-every 10000 --set train.decay_start=50000`, queued by `scripts/extend_after.sh`.
  - Commit 68281f1. 0.44 s/step, 2.4 h. It was slower than the 50k run while diagnostics shared the GPU.
- **Files:**
  - `lr_0.0003/config.yaml` is the 70k config; `config_until_50000.yaml` is the original one.
  - `log.jsonl` covers both phases. Every step appears once, with a `resumed` event at 50000.
  - `console.log` and `console_decay.log` are the two phases' consoles.
- **Continuation (70k → 140k):** resumed from the decayed 70k checkpoint. The learning rate re-warms 0 → 3e-4 over 2k steps, holds until 120k, then decays linearly to 0 at 140k. See [Continuation to 140k](#continuation-to-140k).
  - Queued by `scripts/rewarm_after.sh`. Restarted from the 100k checkpoint by `scripts/restart_rewarm.sh` with `train.early_stop={start: 80000, patience: 5, metric: either}`.
  - Reason for the restart: the EMA validation loss rose 1.6745 → 1.728 between 94k and 100k while the raw one kept falling. Stopping on the EMA alone would have cut the run while it was still improving.
  - Early stopping never fired; no cooldown run was needed. 0.47 s/step, 5.2 h, 36 GB peak.
  - `console_rewarm.log` is the continuation's console. `log.jsonl` has `resumed` events at 70000 and 100000.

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

## Decay to 70k
The run was resumed from 50k with the learning rate falling linearly from 3e-4 to 0 at 70k. It had no loss spikes and no non-finite gradients; the logged learning rate follows the schedule exactly.

| Step | Weights | Test loss (256 clips) | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 50k | EMA | 0.000218 | 21.44 / 0.680 / 0.212 | 31.60 / 0.019 |
| 60k | EMA | 0.000198 | 21.87 / 0.697 / 0.203 | 32.38 / 0.017 |
| 70k | EMA | 0.000183 | 22.48 / 0.721 / 0.190 | 33.20 / 0.015 |
| **70k** | **raw** | **0.000177** | **22.66 / 0.725 / 0.191** | **33.61 / 0.014** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR |
|---|---|---|
| 60k − 50k (EMA) | +0.77 ± 0.03 | +0.43 ± 0.16 |
| 70k − 60k (EMA) | +0.82 ± 0.04 | +0.60 ± 0.15 |
| 70k − 50k (EMA) | +1.59 ± 0.05 | +1.04 ± 0.20 |
| 70k raw − 70k EMA | +0.41 ± 0.03 | +0.19 ± 0.14 |

- **The decay added 1.59 dB teacher-forced PSNR**, as for r8 (+1.55) and r9 (+1.61).
- **At 70k the raw weights beat the EMA** by 0.41 dB teacher-forced. Rollout gains 0.19 ± 0.14 dB, which is within the error.
- **Against r8 and r9 at 70k (all raw, paired):**
  - r8: teacher-forced −0.38 ± 0.07 dB, rollout −0.56 ± 0.34 dB.
  - r9: teacher-forced +0.15 ± 0.07 dB, rollout −0.52 ± 0.25 dB.
  - At 50k (EMA) the gaps were −0.36 to r8 and +0.20 to r9, so the decay leaves the ranking unchanged.
- **The gain sits in the near frames.** Rollout PSNR at generated frames 1 / 8 / 16 / 24: 50k 31.88 / 23.22 / 18.56 / 15.91; 70k EMA 33.65 / 24.28 / 19.21 / 16.96; 70k raw 34.20 / 24.69 / 19.13 / 16.95.
- **Not converged.** Validation loss per 4k steps (raw / EMA): −3.8 / −4.6% at 40k→44k and −2.4 / −3.8% at 46k→50k under the constant learning rate; −5 to −7.5% / −3.5 to −4.0% during the decay, and still −5.3 / −3.0% over the last 4k. Teacher-forced PSNR gained slightly more in the second half of the decay (+0.82) than in the first (+0.77).
- **Samples at 70k** (`step0070000_samples.png`, `step0070000_raw_samples.png`):
  - In clip 2, r6 invents a dark blue room, closer to the true dark teal than its 50k invention.
  - In clip 4, it invents brown and yellow walls without the oversized red targets that r8 and r9 draw.
  - In clip 1, the dark-red wall at the left frame edge is redrawn as a small red patch near the centre in generated frames 4–5. This is the edge-content misplacement seen before in r4, r6 and r9.

## Continuation to 140k

Full evaluations on the same 64 clips. Test loss is on 256 clips.

| Step | Weights | Test loss | Rollout PSNR / SSIM / LPIPS | Teacher-forced PSNR / LPIPS |
|---|---|---|---|---|
| 70k | EMA | 0.000183 | 22.48 / 0.721 / 0.190 | 33.20 / 0.015 |
| 70k | raw | 0.000177 | 22.66 / 0.725 / 0.191 | 33.61 / 0.014 |
| 80k | EMA | 0.000181 | 22.32 / 0.715 / 0.192 | 33.03 / 0.015 |
| 100k | EMA | 0.000182 | 22.13 / 0.707 / 0.192 | 33.14 / 0.014 |
| 120k | EMA | 0.000166 | 22.93 / 0.739 / 0.183 | 33.70 / 0.013 |
| 140k | EMA | 0.000134 | 24.00 / 0.774 / 0.172 | 34.95 / 0.011 |
| **140k** | **raw** | **0.000126** | **24.33 / 0.783 / 0.169** | **35.51 / 0.011** |

Paired over the same 64 clips (mean ± SEM):

| | Teacher-forced PSNR | Rollout PSNR | LPIPS |
|---|---|---|---|
| 80k − 70k (EMA) | −0.17 ± 0.03 | −0.15 ± 0.13 | +0.00 ± 0.00 |
| 100k − 80k (EMA) | +0.11 ± 0.06 | −0.19 ± 0.25 | −0.00 ± 0.01 |
| 120k − 100k (EMA) | +0.56 ± 0.05 | +0.80 ± 0.20 | −0.01 ± 0.01 |
| 140k − 120k (EMA) | +1.25 ± 0.05 | +1.08 ± 0.17 | −0.01 ± 0.01 |
| 140k − 70k (EMA) | +1.75 ± 0.06 | +1.53 ± 0.30 | −0.02 ± 0.01 |
| **140k raw − 70k raw** | **+1.90 ± 0.06** | **+1.67 ± 0.31** | −0.02 ± 0.01 |
| 140k raw − 140k EMA | +0.55 ± 0.03 | +0.33 ± 0.16 | −0.00 ± 0.00 |

- **Same pattern as r9:** +1.90 dB teacher-forced from 70k to 140k (r9: +1.91). Most of it comes in the second decay (+1.25 dB in 120k → 140k). r6 at 140k vs r9 at 140k (raw, paired): teacher-forced +0.14 ± 0.07 dB, rollout −0.24 ± 0.34 dB, i.e. no difference.
- **The re-warm costs before it pays.** Raw validation loss jumped 21% in the first 4k steps (1.66 → 2.01 ×10⁻⁴) and regained the decayed 70k level only around 110k. Under the constant learning rate the EMA weights got worse from 90k to 110k (+2.4%, +1.9% per 10k) while the raw weights improved by about 6% per 10k. With the EMA averaging over ~10k steps at a high learning rate, it is not a reliable stopping signal; hence the `metric: either` restart.
- **Still not converged.** Raw validation loss per 10k steps at 3e-4: −6.0 / −5.7 / −5.8 / −4.2% (80k → 120k). During the decay: −11.4% (120k → 130k) and still −7.7% raw / −3.7% EMA over the last 4k. Both minima are at 140k.
- **Raw weights beat the EMA after the decay** (+0.55 ± 0.03 dB teacher-forced), as at 70k.
- **Rollout PSNR at generated frames 1 / 8 / 16 / 24:** 33.65 / 24.28 / 19.21 / 16.96 at 70k (EMA); 35.78 / 26.87 / 20.87 / 17.71 at 140k (raw).
- **Samples at 140k** (`step0140000_samples.png`, `step0140000_raw_samples.png`): geometry and camera motion hold for all 24 frames.
  - Clip 2: after the turn the rollout invents a dark room, as r9 does.
  - Clip 4: after the yellow wall the rollout now gets the green maze right, but the red targets grow too large.
- **Evaluate raw weights:** `python -m regdit.evaluate ~/runs/stage2_r6_long/lr_0.0003/ckpts/step0140000.pt --data ~/memory_maze/prepared/eval --clips 64 --context 8 --new 24 --steps 50 --batch 32 --save-videos 8 --raw-weights --tag raw`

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
