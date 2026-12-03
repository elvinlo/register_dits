# Design decisions and their rationale (for the paper's method / appendix)

Brief record of choices made during setup, with the evidence or intuition behind each. Dates are 2026.

## Training recipe (12-02)
- Copied from DFoT's public configs, because Po et al. report no optimiser settings: AdamW with betas (0.9, 0.99) and weight decay 1e-3 on weight matrices only, gradient clipping at 1.0, bf16, EMA of weights, v-prediction, cosine schedule with sigmoid loss weighting. Diffusion forcing gives each frame its own noise level, plus Po et al.'s clean prefix so that distant frames are used.
- Schedule: linear warmup, then a constant learning rate. This keeps intermediate checkpoints of different models comparable, lets runs be extended, and the EMA does the averaging. If we want best-final-model numbers, we apply an identical linear cooldown to each model's final checkpoint.

## Learning rate (12-03)
- Swept 1e-4, 2e-4 and 3e-4 for 5k steps on the 12-layer stage-1 model.
  - Validation loss at 5k: 0.00106 / 0.00078 / 0.00068.
  - 3e-4 had one transient spike near step 2k that corrected itself.
- With AdamW, final quality is usually flat within about 2× of the optimum, so the sweep mostly measures early speed. We use 3e-4, a standard starting point, for every stage and variant.

## Model size (12-03)
- Raised from 12 to 18 layers at width 384 (33M → 49M parameters). The main reason is to have 9 cross-frame layers, which allows a finer ablation of register-only layers. Larger models also usually learn more per step.

## Placement of register-only (R) layers (12-03)
- **Priors are weak.**
  - VGGT-Ω spreads its register-only layers through depth (global blocks 2, 6, 9, 14, 20 of 24) and ablates only their share, not their position.
  - Starodubcev et al. show that registers help DiTs when they are present from deeper blocks onward; that concerns where registers exist, not register-only layers.
- **Intuitions used:**
  1. Write before read: an R layer only relays what registers have already gathered from their own frame, and its result reaches patches only through later F/X layers. So no R layer comes first or last.
  2. Frame-to-frame motion (a quarter of a cell or about 15° per step) needs precise token-level cross-frame attention. So the first (layer 2) and last (layer 18) cross-frame layers stay full in every variant.
  3. Registers carry a coarse global summary, which fits middle layers best.
- **Choice:** spread R layers through depth, as VGGT-Ω does, with nested variants.
  - r2: layers 8 and 16 (22% of cross-frame layers, close to VGGT-Ω's 21%).
  - r4: layers 4, 8, 12 and 16 (44%).
  - Placement is treated as a fixed design choice; the share of register-only layers is the variable we ablate.
- **Caveats to state in the paper:**
  - Going from r2 to r4 adds both more R layers and an earlier one (layer 4), so count and position are partly confounded.
  - Patches skip R layers (attention and MLP), so they get 16 (r2) or 14 (r4) layers of compute instead of 18. A loss in quality may therefore partly reflect lost depth rather than lost cross-frame attention. The deferred "2c" control in PLAN.md (R layers replaced by within-frame layers) would separate the two.
  - An alternative r2 placement at layers 8 and 12 would follow the "middle layers are most global" prior more closely.

## Effective temporal reach (12-02)
- Each X layer sees the last W = 8 frames, but stacked layers chain. Information can travel up to (number of X layers) × (W − 1) frames back: 6 × 7 = 42 frames at 12 layers, and about 9 × 7 = 63 frames at 18 layers.
- This matters for stage 3: a revisit is "beyond memory" only if the view was last seen further back than that reach, not merely more than W frames earlier. The window-only control (3b) has the same reach, so the comparison stays fair.

## Evaluation (12-02/03)
- Primary metrics:
  - generation on held-out trajectories, with 8 real frames of context and 24 generated frames;
  - PSNR, SSIM and LPIPS as curves over frames ahead, for both the rollout and teacher-forced next-frame prediction.
- Every number is reported next to a trivial baseline:
  - copying the last real frame (for the rollout);
  - copying the true previous frame (for teacher forcing).
- PSNR rewards blur (the mean of the context frames beats copying on PSNR), so LPIPS and the baseline comparison are the more honest readings.

## Speed and memory at 18 layers (12-03; A100-80GB, batch 64, 32-frame clips)
| Configuration | Seconds per step | Peak memory |
|---|---|---|
| stage 1, eager | 1.01 | 72.3 GB |
| stage 1, `torch.compile` | **0.62** (1.63× faster) | 59.4 GB |
| stage 2 r4, eager | 0.78 | 56.0 GB |

With `torch.compile`, the training losses over 150 steps were identical to the eager run to five digits, so it is
enabled in every config. At 0.62 s/step, a 50k-step stage-1 run takes about 8.6 h. The register-only variants are
faster because patches skip their R layers.

## EMA warmup (12-03)
- Long runs use EMA decay 0.9999, which averages over about 10k steps. Without warmup, the EMA at 10k steps still
  carries the untrained start, so kept-checkpoint evaluations would mislead. From the long runs on, the decay is
  min(0.9999, (1 + step) / (10 + step)), the usual warmup. The 12-02 learning-rate sweep (EMA 0.999, no warmup)
  predates this; its raw-weight numbers are unaffected.
