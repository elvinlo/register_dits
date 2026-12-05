# Checkpoints (2026-12-04)

Checkpoints are too large for git (about 390 MB each, 41 GB in all). There are two copies: the full set in a Thunder Compute snapshot of the last GPU instance, and the key weights on the project laptop.

## Full set: Thunder snapshot `regdit-final-1204`

The last instance, **tnr-1** (1× A100 80 GB), was snapshotted as `regdit-final-1204` (100 GB, about $5/month) and deleted on 2026-12-04. No instance is running. To get everything back, create an instance from the snapshot (`tnr create --snapshot regdit-final-1204`, choosing an A100 80 GB; the new instance gets a new address); the paths below are as they were on tnr-1. Everything below was on tnr-1 when it was snapshotted. tnr-0, tnr-2 and tnr-3 were deleted on 2026-12-04 after every file was copied to tnr-1 and checked by path and size (plus checksums of the final checkpoints). The older environment snapshot `regdit-ready-1203` (before training) is superseded by `regdit-final-1204`.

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

Also in the snapshot: `~/q2/` (memory-evaluation outputs, mirrored in `results/q2_register_memory/eval*/`), `~/q2diag/` (Q2 diagnostics), and `~/archive_tnr{0,2,3}/` (the deleted hosts' consoles, logs and diagnostics, without checkpoints).

## Key weights: local copy

`~/Downloads/register_dits_ckpts/` on the project laptop (7.6 GB, outside the repo) holds 17 checkpoints with model and EMA weights (no optimizer state), plus `step` and `config`. Each was verified by checksum against the instance. They load directly with `python -m regdit.evaluate <file> ... [--raw-weights]`; this was checked on r9 at 240k (identical metrics to the original).

| Run | Files |
|---|---|
| stage1_long | `step0070000.pt` (decayed), `step0140000.pt` |
| stage1_long_seed1, stage1_noreg_long, stage2_r2_long, stage2_r8_long | `step0070000.pt` (decayed) |
| stage2_r4_long, stage2_r6_long, stage2_r9_long | `step0070000.pt` (decayed), `step0140000.pt` |
| stage2_r9_conv | `step0240000.pt` (the Q2 base) |
| q2_stage2_r9_conv_16, q2_stage2_r9_conv_window | `final25k.pt` (main Q2 arms) |
| q2_stage2_r9_long_all, q2_stage2_r9_long_window | `final10k.pt` (preliminary Q2 arms; their base is stage2_r9_long 140k) |

Also there: `tnr1_logs_evals_samples.tar.gz` (1.2 GB) holds everything on tnr-1 except checkpoints: run logs, evaluations, samples, `~/q2`, `~/q2diag`, `~/diag` and the deleted hosts' archives. `strip.py` is the script that made the weight-only files, and `remote_md5.txt` holds the checksums.

The intermediate checkpoints (every 10k) and the optimizer states needed to resume training exist only in the snapshot.
