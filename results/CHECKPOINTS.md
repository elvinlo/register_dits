# Checkpoints (updated 2026-12-18)

Checkpoints are too large for git (about 390 MB each, 41 GB in all). **Only the key weights survive**, on the project laptop (see "Key weights: local copy" below). The full set was kept on GPU instance tnr-1, then in a Thunder Compute snapshot of it. The snapshot was deleted on 2026-12-18 to stop storage charges, so the intermediate checkpoints and optimizer states listed below are gone.

## What the full set held (deleted)

`~/runs/<run>/lr_0.0003/ckpts/step<N>.pt` hold model and EMA weights; `last.pt` also holds the optimizer (for resuming).

| Run | Checkpoints (`ckpts/`) | `last.pt` |
|---|---|---|
| stage1_long (stage 1, seed 0) | 10k–70k every 10k; 80k, 100k, 120k, 140k | 140k |
| stage1_long_seed1 | 10k–70k | 70k |
| stage1_noreg_long | 10k–70k | 70k |
| stage2_r2_long | 10k–70k | 70k |
| stage2_r4_long | 10k–70k; 80k, 100k, 120k, 140k | 140k |
| stage2_r6_long | 10k–70k; 80k, 100k, 120k, 140k | 140k |
| stage2_r8_long | 10k–70k | 70k |
| stage2_r9_long | 10k–70k; 80k, 100k, 120k, 140k | 140k |
| stage2_r9_conv (r9 toward convergence) | 160k, 180k, 200k, 220k, 240k | 240k |
| stage1_lr_sweep | — | 5k |

Q2 (`~/runs/q2/`; each `last.pt` is the final fine-tuned model with optimizer):

| File | What |
|---|---|
| `stage2_r9_conv_base.pt` | Q2 base: r9 at 240k |
| `q2_stage2_r9_conv_16/last.pt` | main run, 16-frame register window, 25k steps |
| `q2_stage2_r9_conv_window/last.pt` | main run, 8-frame control, 25k steps |
| `stage2_r9_long_base.pt` | preliminary base: r9 at 140k |
| `q2_stage2_r9_long_all/last.pt` | preliminary, all earlier registers, 10k steps |
| `q2_stage2_r9_long_window/last.pt` | preliminary, 8-frame control, 10k steps |

Also on tnr-1 (all non-checkpoint files are in the local tarball below): `~/q2/` (memory-evaluation outputs, mirrored in `results/q2_register_memory/eval*/`), `~/q2diag/` (Q2 diagnostics), and `~/archive_tnr{0,2,3}/` (the deleted hosts' consoles, logs and diagnostics, without checkpoints).

## Key weights: local copy

`ckpts/` in the repo checkout on the project laptop (7.4 GB, ignored by git; its own README lists every file) holds 17 checkpoints with model and EMA weights (no optimizer state), plus `step` and `config`. Each was verified by checksum against the instance. They load directly with `python -m regdit.evaluate <file> ... [--raw-weights]`; this was checked on r9 at 240k (identical metrics to the original).

| Run | Files |
|---|---|
| stage1_long | `step0070000.pt` (decayed), `step0140000.pt` |
| stage1_long_seed1, stage1_noreg_long, stage2_r2_long, stage2_r8_long | `step0070000.pt` (decayed) |
| stage2_r4_long, stage2_r6_long, stage2_r9_long | `step0070000.pt` (decayed), `step0140000.pt` |
| stage2_r9_conv | `step0240000.pt` (the Q2 base) |
| q2_stage2_r9_conv_16, q2_stage2_r9_conv_window | `final25k.pt` (main Q2 arms) |
| q2_stage2_r9_long_all, q2_stage2_r9_long_window | `final10k.pt` (preliminary Q2 arms; their base is stage2_r9_long 140k) |

Also there: `tnr1_logs_evals_samples.tar.gz` (1.2 GB) holds everything on tnr-1 except checkpoints: run logs, evaluations, samples, `~/q2`, `~/q2diag`, `~/diag` and the deleted hosts' archives. `strip.py` is the script that made the weight-only files, and `remote_md5.txt` holds the checksums.

Not kept: the intermediate checkpoints (every 10k, including the 50k models and r9 at 160k–220k) and the optimizer states. None of them is used in the paper. Every model the paper reports on is in this local copy. To continue a run, start a fresh optimizer from these weights; to rerun everything, retrain from scratch with the commands in each experiment's README.
