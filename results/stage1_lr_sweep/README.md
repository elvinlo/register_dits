# Stage 1 learning-rate sweep (2026-12-02/03)

**What:** standard causal video DiT (stage 1, 12 layers `FXFXFXFXFXFX`, 32.8M parameters, 8 registers per frame),
trained for 5,000 steps at learning rates 1e-4, 2e-4 and 3e-4 on Memory Maze 9×9 (2,900 training trajectories,
`train0` archive).
- Clips: 32 frames, batch 64.
- Optimizer and noise: constant learning rate after a 1,000-step warmup, EMA 0.999.

**Where:** 1× A100-SXM4-80GB (Thunder Compute), PyTorch 2.12.1+cu130.
- Speed and memory: 0.70 s/step, 48.8 GB peak, data loading about 1% of the time, about 1 h per run.

**Command:** `python scripts/baseline.py --data ~/memory_maze --out ~/runs/baseline --download`. The folder was renamed to `stage1_lr_sweep` afterwards.
- The evaluations were redone afterwards with teacher-forced and copy-baseline metrics (`console_reevaluation.log`).
- No git commit is recorded; the code was copied over by rsync before the first commit.

## Results at step 5,000 (held-out trajectories)

**Test loss:** 256 clips. **Generation:** 64 clips, 8 real frames of context, then 24 frames, 50 sampling steps, EMA weights.

| lr | test loss raw / EMA | rollout PSNR / SSIM / LPIPS | teacher-forced PSNR / SSIM / LPIPS |
|---|---|---|---|
| 1e-4 | 0.00106 / 0.00130 | 16.92 / 0.456 / 0.347 | 19.90 / 0.532 / 0.211 |
| 2e-4 | 0.00078 / 0.00090 | 17.49 / 0.516 / 0.317 | 20.62 / 0.597 / 0.168 |
| **3e-4** | **0.00069 / 0.00079** | **17.84 / 0.534 / 0.315** | **21.13 / 0.624 / 0.152** |
| *copy last context frame* | | *17.27 / 0.543 / 0.300* | |
| *copy true previous frame* | | | *21.54 / 0.672 / 0.122* |

## Reading
- **Learning rate:** higher was better at every point, for every metric.
  - The validation loss is still falling roughly as steps^−0.5 at 5k, with no plateau.
  - All three rates show occasional one-window spikes in training loss (`figures/loss_curves_lr_sweep.png`, panel a). These are not specific to 3e-4, and none affected validation.
  - **Chosen: 3e-4** for all later runs.
- **Against the trivial baselines at 5k:**
  - Rollout: above copying the last context frame on PSNR, but not yet on SSIM or LPIPS.
  - Teacher-forced prediction: still below copying the true previous frame on every metric.
  - So the model does not yet beat copying. Longer training is needed, which is expected at 5k steps.
- **Samples** (`lr_0.0003/eval/step0005000_samples.png`; per clip, rows are ground truth / rollout / teacher-forced):
  - Rollouts are plausible maze views with walls in perspective, but drift to a different-looking corridor within about 10 frames.
  - Teacher-forced frames track the true view closely, including new wall colours as they come into view, but with wobbly wall geometry.
  - Compared with lr 1e-4, the frames are much sharper and less blob-like.

## Files
- `figures/loss_curves_lr_sweep.{pdf,png}`: appendix figure (training loss; validation loss, raw and EMA).
- `summary/summary.md`, `curves.png`, `eval_vs_horizon.png`, `results.json`: tables and metric-vs-horizon plots.
- `lr_*/log.jsonl`: full training and validation log.
- `lr_*/config.yaml`, `run_info_*.json`: configuration and environment.
- `lr_*/eval/step0005000*`: metrics, per-clip arrays, samples (PNG and MP4), test loss.
- `console_sweep.log`, `console_reevaluation.log`: console output.
- Checkpoints (not copied) are on the instance in `~/runs/stage1_lr_sweep/lr_*/last.pt`.
