# Diagnostics plan: what do the registers do? (12-03)

Inference-only analyses of trained checkpoints. They complement the main comparison (quality vs number of R layers)
by asking *how* the models use registers. Everything runs from `scripts/diagnose.py <ckpt>`, takes minutes on one
GPU, and writes to `diag/<run>/step<N>/`. Results are tabulated in the experiment READMEs under `results/` (a separate plotting script was planned but not needed).

## Models
- Final EMA checkpoints of stage 1 (two seeds), r2, r4 (two seeds), r6, r9, and stage 1 without registers (where applicable).
- The training trajectory, from the kept checkpoints at 10k–50k, for one stage-1 run and r4.

## D1. Where does attention go? (descriptive)
- **Setting:** 256 eval clips of 16 frames. Frames 0–14 are clean. Frame 15 is noisy at u = 0.5, as during generation.
- **Query groups:** {noisy frame, clean frames with a full window (7–14)} × {patch, register}.
- **Measure:** for every layer and head, the attention mass to keys by (frame distance d = 0..15) × (key type: patch, register).
- **Read-outs:**
  - In **X layers**: the share to own-frame vs past-frame tokens, and among past-frame tokens the share to registers.
    - Registers are 8 of 72 tokens per frame (11%). Past-register mass well above 11% means past frames are read mainly through their registers.
    - Compare stage 1 vs r2/r4: do models with R layers lean more on registers in their remaining X layers?
  - In **R layers**: the distance profile. Do registers read mostly the previous frame, or the whole window?
  - In **F layers**: how much patches attend to their own frame's registers. This shows whether registers act as within-frame summaries or attention sinks.
- **Caveat:** attention weights show routing, not use. D3 tests use.

## D2. What do the registers encode? (linear probes)
- **Features:** after every layer, the mean of the 8 register tokens and, as a comparison, the mean of the 64 patch tokens. Both are 384-dim.
- **Clips:** clean clips of 32 frames, read at frames t ∈ {16, 20, 24, 28}. 2048 training-split clips to fit the probes, 512 eval-split clips to test them. Train and test come from different episodes and mazes.
- **Probe:** ridge regression on standardized features. λ is chosen on a clip-level 80/20 split of the probe-training set. Score: test R², averaged over target dimensions after standardizing each.
- **Targets**, for lags k ∈ {0, 1, 2, 4, 8, 12, 16}:
  - **Pose of frame t − k relative to frame t:** forward and left displacement in frame t's egocentric coordinates, plus the heading change as (cos, sin).
    - The model is given each frame's absolute pose only at that frame. Recovering the displacement to an earlier frame therefore requires information carried from that frame.
    - k = 0 is the absolute pose itself, an input, and serves as the **positive control**.
  - **Appearance of frame t − k:** an 8×8 RGB thumbnail (192-dim).
- **Baselines** (no model):
  - **input(t):** thumbnail plus pose of frame t. What is available without any memory.
  - **input window(t−7..t):** thumbnails plus poses of the 8 frames inside one attention window. What a perfect within-window memory could know.
- **Read-outs:**
  - R² vs lag for registers and patches at each layer.
  - **The key comparison:** for k ≥ 8 (beyond one window), do register features beat the *input window* baseline? If so, the network carries information beyond the window, possibly by chaining across layers.
  - Comparison across models: does r4 or r9 put more past information into registers than stage 1?
- **Caveats:**
  - A mean over registers can hide information split across individual registers. Concatenated registers would be 3072-dim and need more probe data; deferred.
  - Linear decodability is a lower bound on what is present.
  - **The agent moves at a constant 0.25 units per frame** (median and 90th percentile are equal). Displacement to frame t − k
    can therefore partly be extrapolated from motion inside the window. A model probe beating the *linear* window
    baseline on pose is not by itself evidence of memory: the model reads the window non-linearly. The thumbnail
    targets at k ≥ 8 and the D3 cuts are the cleaner tests.

## Data check: how often do clips revisit a view from beyond the window? (12-03)
- **Definition:** frame t shows a view last seen at least 8 frames earlier (same position within 0.5 units and heading within 45°), and that
  older view is absent from the current window. Measured on 1000 eval trajectories.
- **Result:** 0.1–0.2% of frames in 32-frame clips (the training length), 1.2% at 64, and about 6% at 128 (median gap about 70
  frames). The finding is the same with 1 unit and 30°.
- **Consequences:**
  - Stages 1–2 give essentially no training signal for memory beyond the window.
  - Stage 3 needs long clips, and an evaluation restricted to revisit frames: a clip-average metric would dilute the effect about 16×.

## D3. Do the models rely on the register pathway? (causal interventions)
- **Setting:** 256 eval clips of 32 frames. Frames 0–15 are clean. Frames 16–31 are noisy at u ∈ {0.2, 0.5, 0.8}. Same v-MSE as the fixed-level validation metric.
- **Measure:** the relative increase in v-MSE when an attention path is cut at inference. No retraining.

| Cut | What is removed | Question |
|---|---|---|
| `r_past` | R layers: registers see only their own frame's registers | How much does the register cross-frame path carry? (r-models only) |
| `x_past_reg` | X layers: nobody attends to past-frame registers | Do X layers use past registers at all? |
| `x_past_patch` | X layers: nobody attends to past-frame patches (only past registers remain) | Can the model run on registers alone, zero-shot? |

- **Caveat:** cutting a path the model was trained with is off-distribution. A large increase shows reliance, not that the path is necessary in principle.

## Implementation notes
- D1 and D3 use `regdit.diagnostics.traced_forward`: the same computation as `VideoDiT.forward`, with explicit attention over masks so weights can be read and paths cut. A test checks that it matches `VideoDiT.forward` when nothing is cut.
- D2 reads block outputs from the real forward through hooks.
- Order of work: run everything on the 20k checkpoints first, to debug and sanity-check (positive controls, baselines). Then run on final checkpoints as runs finish.
