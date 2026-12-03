# Figures

- `q1_curves.png/.pdf`: training loss, validation loss, test loss, teacher-forced PSNR, rollout PSNR and rollout LPIPS against training step for all eight Q1 runs, overlaid.
- `q1_vs_stage1.png/.pdf`: the same runs relative to stage 1 seed 0: the validation-loss ratio, and paired per-clip PSNR differences (mean ± SEM over 64 clips) at every full evaluation.

Made with `python scripts/plot_runs.py --root <dir> --out results/figures/q1`.
- `<dir>` holds `<exp>/lr_0.0003/{log.jsonl, eval/}` for each run: `results/`, or a fresh copy from the instances while runs are still training.
- **Snapshot of 2026-12-03, 17:10 EST:**
  - r6, r8 and r9 have finished the decay to 70k.
  - Stage 1 seed 0, seed 1, r2 and r4 are mid-decay, so only their logs extend past 50k.
  - Stage 1 without registers has not started its decay.
