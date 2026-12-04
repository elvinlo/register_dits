# Checkpoints (2026-12-04)

All checkpoints are on the one remaining instance, **tnr-1** (Thunder Compute, 1× A100 80 GB, `ssh tnr-1`). tnr-0, tnr-2 and tnr-3 were deleted on 2026-12-04 after every file was copied to tnr-1 and checked by path and size (plus checksums of the final checkpoints). The environment snapshot `regdit-ready-1203` still exists.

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

Also on tnr-1: `~/q2/` (memory-evaluation outputs, mirrored in `results/q2_register_memory/eval*/`), `~/q2diag/` (Q2 diagnostics), and `~/archive_tnr{0,2,3}/` (the deleted hosts' consoles, logs and diagnostics, without checkpoints).
