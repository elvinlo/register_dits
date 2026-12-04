# Figures

- `q1_curves.png/.pdf`: training loss, validation loss, test loss, teacher-forced PSNR, rollout PSNR and rollout LPIPS against training step for all eight Q1 runs, overlaid.
- `q1_vs_stage1.png/.pdf`: the same runs relative to stage 1 seed 0: the validation-loss ratio, and paired per-clip PSNR differences (mean ± SEM over 64 clips) at every full evaluation.

Made with `python scripts/plot_runs.py --root <dir> --out results/figures/q1`.
- `<dir>` holds `<exp>/lr_0.0003/{log.jsonl, eval/}` for each run: `results/`, or a fresh copy from the instances while runs are still training.
- `--max-step` (default 70000) is the last step drawn; runs that continue past it (the 70k → 140k continuations) are cut there.
- **Snapshot of 2026-12-03, 22:50 EST:** every run has finished the decay to 70k, and every 70k checkpoint has a raw-weight evaluation (hollow markers). Stage 1 seed 0's log already contains the start of its continuation, which `--max-step 70000` cuts off.

## 140k figures (2026-12-04)

- `q1_140k_curves.png/.pdf`, `q1_140k_vs_stage1.png/.pdf`: the same two figures drawn to 140k (`python scripts/plot_runs.py --root results --out results/figures/q1_140k --max-step 140000`). Stage 1 seed 0, r4, r6 and r9 continue to 140k (re-warm to 3e-4 at 70k, decay to 0 from 120k); the other runs stop at 70k. Evaluations past 70k use EMA weights; the raw-weight comparison at 140k is the table in the results index.
- `continuations.png/.pdf`: training loss, raw and EMA validation loss, and learning rate of the four continued runs (`python scripts/plot_continuations.py --root results --out results/figures/continuations`). Stage 1 seed 0 has the lowest validation loss throughout; the re-warm at 70k costs every run 18–21% raw validation loss, regained by 100–110k.
