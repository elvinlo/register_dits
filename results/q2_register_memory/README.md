# Q2: can registers kept beyond the window serve as memory? (preliminary, from r9 at 140k)

- **Question:** r9 routes all history through its 8 registers per frame, and its register-only (R) layers see the registers of the last 8 frames. Chained over 9 R layers, the window reaches back at most 63 frames. If the R layers instead see the registers of *every* earlier frame (`model.register_memory: all`), does the model predict better when it returns to a view it saw more than 63 frames ago?
- **Base:** r9 decayed at 140k (`../stage2_r9_long/`, raw weights), frozen as `~/runs/q2/stage2_r9_long_base.pt` on tnr-3.
- **Two fine-tuning arms, identical except `model.register_memory`** (`configs/stage3a.yaml`, run in parallel on one A100 by `scripts/q2_after.sh`):
  - 128-frame clips, batch 16, lr 1e-4, warm-up 1k, linear decay from 8k, 10k steps, EMA 0.999, 0.48 s/step.
  - **all:** R layers see the registers of every earlier frame.
  - **window:** R layers see the last 8 frames, as in pre-training. This arm controls for the extra training and the longer clips.
  - Zero-shot (no fine-tuning), switching the base to "all" raises the loss by 342%, so the "all" arm has to adapt.
- **Evaluation** (`scripts/memory_eval.py`): 256 held-out 128-frame clips. For each target frame t, frames 0..t−1 are clean and frame t is noised to level 0.2 / 0.5 / 0.8. Recorded per frame: v-MSE (and x0-PSNR).
  - Frames are grouped by the gap since the agent last saw the same view in a separate earlier visit (position within 0.5 maze units, heading within 45°): first visit, 1–8, 9–32, 33–63, 64+ frames.
  - Revisits are rare: about 92% of frames are first visits, 2.7% have gap 33–63 and 4.0% have gap 64–127.
- **Files:**
  - `eval/`: memory_eval outputs, `<base>_{base,all,window}_{raw,ema}.{npz,json}`.
  - `arms/{all,window}/`: fine-tuning logs and configs.
  - `console.log`: the Q2 driver's console.
  - `q2_error_by_gap.png`: the figure (`python scripts/plot_q2.py --root results/q2_register_memory/eval --out results/q2_register_memory/q2_error_by_gap`).

## Adaptation: the "all" arm has not caught up after 10k steps

Validation loss (64 clips of 128 frames, ×10⁻⁴, raw / EMA):

| Step | all | window | all vs window (raw) |
|---|---|---|---|
| 2k | 1.464 / 1.377 | 1.302 / 1.208 | +12% |
| 4k | 1.368 / 1.295 | 1.278 / 1.200 | +7% |
| 6k | 1.370 / 1.268 | 1.291 / 1.197 | +6% |
| 8k | 1.361 / 1.248 | 1.287 / 1.188 | +6% |
| 10k (decayed) | 1.221 / 1.224 | 1.173 / 1.174 | +4% |

- The gap shrinks but does not close. Any comparison below is between a fully adapted "window" arm and a partly adapted "all" arm, which favours "window" everywhere.
- The "window" arm also improves (base → window: about −2% v-MSE on every bucket), because the 140k base was not converged.

## Early targets are off-distribution for the "all" arm only

![error by gap](q2_error_by_gap.png)

- The bottom row shows the "all" arm against "window" by target position. For t < 56 it is +36% / +120% / +270% worse (noise 0.2 / 0.5 / 0.8); for t ≥ 65 it is about 4–13% worse, with a sharp step between them.
- **Cause:** fine-tuning keeps a clean prefix longer than half the clip with probability 0.5 (`diffusion.p_prefix`; prefix length 65–127). Otherwise every frame is noised (diffusion forcing).
  - So the "all" arm only ever trained on a clean history of 65+ frames.
  - The evaluation's clean 8–64-frame histories are new to it.
  - The "window" arm only sees 8 frames back, so the history length makes no difference to it.
- **Therefore only targets t ≥ 65 are compared.** All revisits with gap 64+ are in that range anyway. `memory_eval.py --compare`'s whole-clip buckets (in `console.log`) mix in the early targets and overstate the cost of "all" (+61% at noise 0.5 on first visits).

## Result (targets t ≥ 65, raw weights, mean ± SEM over clips)

v-MSE relative to the "window" arm:

| Gap since last visit | all, noise 0.2 / 0.5 / 0.8 | base (no fine-tune), noise 0.2 / 0.5 / 0.8 |
|---|---|---|
| first visit | +4.3 ± 0.1 / +10.1 ± 0.2 / +12.9 ± 0.3% | +1.8 / +2.1 / +1.7% |
| 1–8 | +5.5 ± 0.8 / +12.8 ± 1.7 / +14.9 ± 2.8% | +1.8 / −0.6 / +1.3% |
| 9–32 | +4.9 ± 0.8 / +8.5 ± 2.0 / +17.5 ± 4.1% | +1.1 / +2.0 / +7.4% |
| 33–63 | +4.9 ± 0.4 / +11.5 ± 1.1 / +13.3 ± 1.2% | +2.2 / +2.5 / +1.2% |
| **64+** (beyond the window's reach) | **+3.5 ± 0.4 / +9.2 ± 0.6 / +12.1 ± 1.0%** | +1.6 / +1.3 / +2.1% |

- **No sign that registers beyond the window are used as memory.** If they were, the "all" arm's penalty should shrink, or turn into a gain, on revisits beyond reach (64+) relative to first visits.
  - It shrinks by under 1 point at every noise level: 4.3 → 3.5, 10.1 → 9.2, 12.9 → 12.1. That is within about 2 SEM.
  - The base model shows a similar small dip (1.8 → 1.6, 2.1 → 1.3).
- EMA weights give the same picture (64+ vs window: +3.9 / +9.7 / +13.1%).
- **What this does and does not show:**
  - After 10k fine-tuning steps from an unconverged base, letting the R layers see all earlier registers costs 4–13% everywhere and buys nothing measurable on far revisits.
  - It does not show that registers cannot serve as memory. The "all" arm is still adapting (+4% validation loss), and far revisits are only 4% of frames, about 1.5k frames in 123 clips.
- **Follow-up (running):** r9 is being trained further toward convergence (`stage2_r9_conv` on tnr-1: lr 1e-4 from 140k, decayed to 0 at 240k). Q2 is then repeated from that checkpoint with targets t ≥ 65 only (`T_MIN=65 WEIGHTS=raw bash scripts/q2_after.sh stage2_r9_conv ...`). From a converged base, the "window" arm should barely move, so any gain of the "all" arm is due to the longer register window.
