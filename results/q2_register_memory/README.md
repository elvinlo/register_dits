# Q2: can registers kept beyond the window serve as memory?

**Answer from this experiment: no.** Starting from r9 trained to near convergence, letting the register-only (R) layers see the registers of the last 16 frames instead of 8 brings no gain on revisits beyond the 8-frame window's reach. After 25k steps of fine-tuning the 16-frame arm matches the 8-frame control everywhere, to within about 1% v-MSE, and is no better on far revisits than on first visits (difference-in-differences +0.1 ± 0.3 points at noise 0.2). The arm does read the older registers: cutting them at inference costs 1–4%, and its last R layer sends half its attention 8–15 frames back. But neither the cost of the cut nor that attention is any larger on far revisits than on first visits, its registers hold nothing extra about frames 32+ back, and swapping all history 64+ frames back for another clip's history changes its error by under 0.05%. The older registers serve as general recent context, not as memory of earlier views. The preliminary run (below) gave the same answer with a larger window and a less converged base.

## Setup (main run)

- **Question:** r9 (`FRFRFRFRFRFRFRFRFR`) routes all history through its 8 registers per frame. Its R layers see the registers of the last 8 frames, so chained over 9 R layers the history reaches back at most 9 × 7 = 63 frames. With a 16-frame register window it reaches 9 × 15 = 135 frames, more than a whole 128-frame clip. Does the model then predict a view better when it returns to it after more than 63 frames?
- **Base:** r9 trained toward convergence, raw weights at 240k ([stage2_r9_conv](../stage2_r9_conv/)). A converged base means the control arm should barely move, so any difference between the arms comes from the register window, not from more training.
- **Two fine-tuning arms, identical except `model.register_memory`** (`configs/stage3a.yaml` via `scripts/q2_after.sh`, one arm per A100):
  - 128-frame clips, batch 16, lr 1e-4, warm-up 1k, constant to 20k, linear decay to 0 at 25k, EMA 0.999. 0.24–0.28 s/step.
  - **16** (tnr-1): R layers see the registers of the last 16 frames (`model.register_memory=16`; added in commit 7a62f4f).
  - **window** (tnr-2): R layers see the last 8 frames, as in pre-training. This arm controls for the extra training and the longer clips.
  - The user chose a 16-frame window over "all earlier frames" (the preliminary run's arm) and asked for more than 10k fine-tuning steps, since nobody knew how long adapting to a longer register context would take.
- **Evaluation** (`scripts/memory_eval.py --t-min 65`, raw weights): 256 held-out 128-frame clips. For each target frame t ≥ 65, frames 0..t−1 are clean and frame t is noised to level 0.2 / 0.5 / 0.8. Per-frame v-MSE is grouped by the gap since the agent last saw the same view in a separate earlier visit (position within 0.5 maze units, heading within 45°).
  - Only t ≥ 65 is evaluated: fine-tuning keeps a clean prefix of 65–127 frames (see the preliminary section), so shorter clean histories are off-distribution.
  - Buckets at t ≥ 65: first visit 13,797 frames; gap 1–8: 170; 9–32: 90; 33–63: 599; **64+: 1,472 frames in 123 clips** (beyond the 8-frame arm's reach, within the 16-frame arm's).
- **Files:**
  - `eval_conv/`: memory_eval outputs `stage2_r9_conv_{base,16,window}_raw.{npz,json}`, plus `16cut8_raw`, `16_ema`, `window_ema` and `{16,window}_swap64_raw` (see below).
  - `diag_conv/`: attention-by-lag and probe results for the base and both arms (`scripts/q2_diagnose.py`).
  - `arms_conv/{16,window}/`: fine-tuning logs, configs, consoles, and `q2_extend.sh`; `aborted30k/` holds the logs of the first, aborted launch.
  - `console_conv_tnr1.log`, `console_conv_tnr2.log`: the Q2 driver's consoles.
  - `q2_conv_error_by_gap.png`: `python scripts/plot_q2.py --root results/q2_register_memory/eval_conv --base stage2_r9_conv --arm 16 --out results/q2_register_memory/q2_conv_error_by_gap`.

### Decision log (made while the user was asleep, as delegated)

1. 07:22 EST: launched both arms at 30,000 steps.
2. About 1.2k steps later: restarted both at 18,000 steps, to be sure of finishing before the deadline. The speed estimate behind this (0.56–0.58 s/step) was wrong: it was the console's running average, which includes the ~80 s compile. The aborted logs are in `arms_conv/*/aborted30k/`.
3. Measured speed was about 0.24–0.35 s/step, so both arms were extended to 25,000 steps by resuming from their 5k checkpoints with `STEPS=25000 EXTRA=train.resume=true` (`arms_conv/*/q2_extend.sh`). Before 5k the learning rate is a constant 1e-4 under either schedule, so this is the same as a 25k launch. `log.jsonl` shows one `resumed` event at 5000 with `steps: 25000, decay_start: 20000`.
4. Kept 25k rather than extending again: by 10k the 16-frame arm's raw validation loss had already matched the control's (table below).
5. After the main result, ran two extra evaluations (no training): the 16-frame arm with its register window cut back to 8 frames at inference, and EMA weights for both arms.

## Adaptation: the 16-frame arm catches up by 8–10k steps

Validation loss (64 clips of 128 frames, ×10⁻⁴, raw / EMA):

| Step | 16 | window | 16 vs window (raw / EMA) |
|---|---|---|---|
| 2k | 1.189 / 1.088 | 1.143 / 1.035 | +4.0 / +5.2% |
| 4k | 1.160 / 1.060 | 1.138 / 1.034 | +2.0 / +2.5% |
| 6k | 1.161 / 1.052 | 1.151 / 1.034 | +0.8 / +1.7% |
| 8k | 1.148 / 1.045 | 1.146 / 1.029 | +0.2 / +1.5% |
| 10k | 1.146 / 1.035 | 1.148 / 1.025 | −0.1 / +1.0% |
| 14k | 1.144 / 1.035 | 1.140 / 1.025 | +0.4 / +1.0% |
| 20k | 1.151 / 1.025 | 1.151 / 1.020 | +0.0 / +0.5% |
| 25k (decayed) | 0.991 / 0.992 | 0.987 / 0.987 | +0.4 / +0.5% |

- **Fully adapted.** The raw gap closes by 8–10k steps and stays within ±0.4% for the remaining 15k; the EMA gap lags, as the EMA averages older weights, and ends at +0.5%.
- **The control arm moved little.** Its constant-rate validation loss was flat (1.13–1.15 from 2k to 20k); the final drop is the decay. On the memory evaluation the base is 0–1.6% worse than the control on first visits and far revisits (table below), against about 2% at every noise level for the preliminary run's 140k base.
- **Training health:** no non-finite gradients and no Tracebacks on either arm; gradient norm about 0.001 throughout.

## Result (targets t ≥ 65, raw weights, mean ± SEM over clips)

![error by gap](q2_conv_error_by_gap.png)

v-MSE relative to the "window" arm:

| Gap since last visit | 16, noise 0.2 / 0.5 / 0.8 | base (no fine-tune), noise 0.2 / 0.5 / 0.8 |
|---|---|---|
| first visit | +0.8 ± 0.1 / +0.6 ± 0.1 / −0.4 ± 0.2% | +1.5 / +0.2 / +0.0% |
| 1–8 | +0.9 ± 0.5 / +1.4 ± 1.2 / −1.9 ± 2.1% | +1.9 / +2.5 / +1.6% |
| 9–32 | +1.4 ± 0.6 / +2.7 ± 1.4 / +4.5 ± 2.7% | +2.0 / +1.7 / −0.8% |
| 33–63 | +0.6 ± 0.3 / +0.9 ± 0.6 / −0.1 ± 0.6% | +1.6 / +1.2 / +0.1% |
| **64+** (beyond the 8-frame reach) | **+0.9 ± 0.2 / +0.4 ± 0.4 / +0.8 ± 0.6%** | +1.6 / +0.1 / −0.4% |

**Difference-in-differences** (per clip: mean log ratio 16/window on the far-revisit frames minus that on first-visit frames, in the same clip; then mean ± SEM over clips). Memory use would make this negative.

| | noise 0.2 | noise 0.5 | noise 0.8 |
|---|---|---|---|
| 64+ − first (123 clips) | +0.09 ± 0.25 | +0.10 ± 0.47 | +1.50 ± 0.65 |
| 33–63 − first (61 clips) | −0.13 ± 0.28 | +0.11 ± 0.57 | +0.05 ± 0.72 |
| Preliminary ("all" vs window, 140k base): 64+ − first | −0.72 ± 0.39 | −0.68 ± 0.69 | −0.50 ± 1.04 |

- **No sign that the extra registers are used as memory.** On far revisits the 16-frame arm is as close to the control as on first visits. At noise 0.2 the data rule out a far-revisit benefit larger than about 0.4% (2 SEM); at noise 0.8, where the model has to rely most on context, the 16-frame arm is if anything slightly worse on far revisits (+1.5 ± 0.65 points, 2.3 SEM).
- **The 16-frame window costs almost nothing.** The arm is 0.6–0.8% worse than the control on first visits at noise 0.2 and 0.5 and 0.4% better at noise 0.8, against 4–13% worse for the preliminary "all" arm. So the cost seen in the preliminary run was mostly incomplete adaptation and the unconverged base, not the longer register window itself.
- **The preliminary run's small negative difference-in-differences** (−0.5 to −0.7 points, under 2 SEM) does not replicate here.
- **Revisits are not easier even for the control.** In the control arm, v-MSE on 64+ revisits (0.00271 / 0.00100 / 0.00103) is about the same as on first visits (0.00273 / 0.00100 / 0.00092) and higher at noise 0.8. So in these clips there is little measurable headroom for memory at this evaluation: with clean recent frames, the next frame is predictable mostly from the last few frames.

## Does the 16-frame arm use registers older than 8 frames at all?

Two extra evaluations, no training (`eval_conv/stage2_r9_conv_16cut8_raw.*`: `memory_eval.py <16-arm last.pt> --raw-weights --register-memory window`; `eval_conv/stage2_r9_conv_{16,window}_ema.*`). v-MSE ratios at t ≥ 65, mean ± SEM over clips, noise 0.2 / 0.5 / 0.8:

| | first visit | 64+ | difference-in-differences, 64+ − first (points) |
|---|---|---|---|
| 16 with its window cut to 8 frames, vs 16 | +1.0 ± 0.1 / +2.2 ± 0.1 / +4.0 ± 0.2% | +0.5 ± 0.3 / +1.8 ± 0.4 / +2.2 ± 0.5% | −0.39 ± 0.26 / −0.27 ± 0.47 / −1.99 ± 0.62 |
| 16 with its window cut to 8 frames, vs window | +1.9 / +2.8 / +3.7% | +1.4 / +2.3 / +3.0% | −0.30 ± 0.32 / −0.16 ± 0.52 / −0.49 ± 0.71 |
| 16 vs window, EMA weights | +0.6 / +0.6 / −0.2% | +0.5 / +0.2 / +1.2% | −0.02 ± 0.22 / −0.29 ± 0.49 / +1.68 ± 0.62 |

- **The 16-frame arm does read the older registers.** Taking away registers 9–16 frames back at inference costs 1–4% v-MSE, most at high noise, where the model leans hardest on context.
- **But it uses them as general recent context, not as memory of specific views.** The cut costs no more on far revisits than on first visits; if anything less (difference-in-differences negative, −2.0 ± 0.6 points at noise 0.8). A memory of earlier views would make far revisits lose the most.
- **The control arm gets the same context another way.** Trained with only 8 frames of registers, it ends level with the 16-frame arm. So the extra reach is redundant for this objective, not unusable.
- **EMA weights give the same result** as raw weights. The window arm's EMA and raw weights differ by at most 0.4%.

## Diagnostics: where the R layers look, what the registers hold, and whether distant history matters

All inference-only, raw weights, on the fine-tuned arms and the 240k base. Outputs: `diag_conv/<model>/{attention,probes}.{json,npz}` (`scripts/q2_diagnose.py`), and `eval_conv/stage2_r9_conv_{16,window}_swap64_raw.*` (`scripts/memory_eval.py --swap-older 64`).

**1. Attention by lag.** Targets t ≥ 65 of 256 held-out clips, frame t at noise 0.5, the rest clean: 438 far revisits (gap ≥ 64) and 1,024 first visits. Share of the attention of frame t's registers going to registers 0, 1–7 and 8–15 frames back, averaged over heads and the 8 query registers (first visits; mean over clips, SEM ≤ 0.002):

| R layer (block) | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 |
|---|---|---|---|---|---|---|---|---|---|
| 16-frame arm, lags 8–15 | 0.044 | 0.046 | 0.040 | 0.041 | 0.032 | 0.058 | 0.077 | 0.147 | **0.502** |
| 16-frame arm, own frame | 0.31 | 0.50 | 0.40 | 0.35 | 0.41 | 0.36 | 0.47 | 0.51 | 0.06 |
| 8-frame control, own frame | 0.30 | 0.55 | 0.42 | 0.37 | 0.44 | 0.39 | 0.53 | 0.60 | 0.13 |

- **The 16-frame arm looks at the older registers,** most in its last R layer, which sends half its attention 8–15 frames back. The control and the base (identical to the control to within 0.01) put exactly zero there, as their mask requires.
- **That attention does not depend on whether the view is a far revisit.** Far revisit minus first visit, on the lag 8–15 share: between −0.001 and +0.003 in every layer, against SEMs of 0.000–0.001. Memory retrieval would raise attention to the past on revisits.

**2. Linear probes on the registers.** Ridge probes on the 8 registers of frame t (concatenated) after each R layer, best layer; trained on 512 training clips, tested on 256 held-out clips (other mazes); targets for t = 68, 72, …, 124. "Input" is the same probe on frame t's own thumbnail and pose (no history). Test R²:

| Target | input (frame t only) | base | 8-frame control | 16-frame arm |
|---|---|---|---|---|
| 8×8 thumbnail of frame t−8 | 0.225 | 0.336 | 0.343 | **0.370** |
| thumbnail of frame t−16 | 0.190 | 0.202 | 0.203 | **0.222** |
| thumbnail of frame t−32 | 0.174 | 0.178 | 0.179 | 0.179 |
| thumbnail of frame t−64 | 0.157 | 0.158 | 0.158 | 0.158 |
| pose of frame t−8, relative to t | 0.071 | 0.818 | 0.825 | **0.846** |
| relative pose of frame t−16 | 0.043 | 0.500 | 0.503 | **0.550** |
| relative pose of frame t−32 | 0.034 | 0.341 | 0.343 | 0.352 |
| relative pose of frame t−64 | 0.018 | 0.258 | 0.258 | 0.258 |

- **The wider window stores a little more about frames 8–16 back** (thumbnail R² +0.03 at lag 8 and +0.02 at lag 16; relative pose +0.02 and +0.05), matching the attention it pays there.
- **Nothing extra beyond 32 frames.** At lag 64 all three models are identical; the thumbnail is no better than predicting it from frame t itself (views are similar), and the relative-pose R² of 0.26 is the same for the control, which cannot see 64 frames back, so it comes from correlates of the current pose, not from memory.
- **"Been here before" probe** (far revisit vs first visit at t ≥ 65; 6,833 training samples, 2,745 positive; 3,312 test, 1,264 positive): test AUC 0.60 for the registers of all three models (base 0.612, control 0.603, 16-frame arm 0.601), below the 0.710 of a probe on frame t's thumbnail, pose and time alone. Revisits are predictable from where the agent is and how late in the clip it is; the registers add no history-based signal, and the 16-frame arm none over the control.

**3. Distant-history swap.** For every target t ≥ 65, frames 0..t−64 (lag ≥ 64) and their poses are replaced by another clip's, with the same noise draws; v-MSE compared with the unswapped run on the same frames (mean ± SEM over clips, noise 0.2 / 0.5 / 0.8):

| | first visit | far revisit (64+) | 64+ − first (points) |
|---|---|---|---|
| 8-frame control | 0 exactly | 0 exactly | 0 |
| 16-frame arm | +0.01 ± 0.01 / +0.00 ± 0.01 / −0.01 ± 0.01% | +0.00 ± 0.03 / −0.01 ± 0.04 / +0.03 ± 0.04% | +0.00 ± 0.03 / −0.02 ± 0.05 / +0.05 ± 0.04 |

- **Masking check:** the control's outputs are bit-identical on every frame, as its 63-frame chained reach requires.
- **The 16-frame arm can be reached by distant history** (single frames change by up to 9%), **but does not depend on it:** replacing everything 64+ frames back with a different clip's history changes its error by under 0.05% on average, on far revisits as on first visits. So whatever flows in from that far back carries no information the model relies on.

**Together:** the 16-frame arm attends to registers 8–15 frames back and stores slightly more about that range, but its attention does not change on revisits, its registers hold nothing extra about frames 32+ back, and its predictions are indifferent to history 64+ frames back. Within this objective, the wider register window is used as a bit more recent context, never as memory.

## What this does and does not show

- **Shows:** for r9 on Memory Maze, with targets that have a clean history of 65+ frames, widening the register window from 8 to 16 frames (chained reach 63 → 135 frames) and fine-tuning 25k steps until the validation loss has adapted gives no measurable improvement on revisits beyond 63 frames, with a resolution of about 0.5% v-MSE at noise 0.2.
- **Mechanism (diagnostics above):** the extra reach is used as recent context (frames 8–15 back), not retrieved on revisits, not stored beyond about 32 frames, and not relied on beyond 64.
- **Does not show** that registers cannot carry long-range memory:
  - Revisit frames are 4% of targets, and the one-step denoising objective with 64+ clean frames rewards local prediction; neither the training loss nor this evaluation rewards memory specifically. A task where memory is necessary (e.g. predicting a view after a long excursion with no recent overlap, or generating many frames before the revisit) would be a stronger test.
  - One seed per arm; one base model (r9); 8 registers per frame.
  - The R layers are trained with diffusion forcing on 128-frame clips only; longer clips might make memory pay off.
- **Not tested:** registers of all earlier frames from the converged base (the user ruled out further "all" runs), and patch-level memory.

## Preliminary run: r9 at 140k, "all" vs "window", 10k steps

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

### Adaptation: the "all" arm has not caught up after 10k steps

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

### Early targets are off-distribution for the "all" arm only

![error by gap](q2_error_by_gap.png)

- The bottom row shows the "all" arm against "window" by target position. For t < 56 it is +36% / +120% / +270% worse (noise 0.2 / 0.5 / 0.8); for t ≥ 65 it is about 4–13% worse, with a sharp step between them.
- **Cause:** fine-tuning keeps a clean prefix longer than half the clip with probability 0.5 (`diffusion.p_prefix`; prefix length 65–127). Otherwise every frame is noised (diffusion forcing).
  - So the "all" arm only ever trained on a clean history of 65+ frames.
  - The evaluation's clean 8–64-frame histories are new to it.
  - The "window" arm only sees 8 frames back, so the history length makes no difference to it.
- **Therefore only targets t ≥ 65 are compared.** All revisits with gap 64+ are in that range anyway. `memory_eval.py --compare`'s whole-clip buckets (in `console.log`) mix in the early targets and overstate the cost of "all" (+61% at noise 0.5 on first visits).

### Result (targets t ≥ 65, raw weights, mean ± SEM over clips)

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
- **Follow-up (done):** repeated from r9 trained toward convergence, with a 16-frame register window and 25k steps; see the main result above.
