# Register attention in small causal video DiTs: plan

Course project (CS 2883r). Agreed 2026-12-02. Numbers marked *(est.)* are estimates to confirm with the first Stage 1 runs. How to run: README.md. This is the plan as agreed before training; what was actually run, with every deviation, is in results/README.md.

## Questions
1. **Q1.** Can a causal video DiT keep its prediction quality when some cross-frame layers are register-only, as in VGGT-Ω?
2. **Q2.** Do the registers of earlier frames, kept beyond the recent window, work as memory?

## Data: Memory Maze (Pašukonis, Lillicrap, Hafner, ICLR'23)
- Each frame is a first-person 64×64 RGB view. Every step also records the agent's position and heading, the maze layout and the target positions; the model never sees these, and we use them for evaluation.
- We start with a subset of about 5k trajectories from the 9×9 mazes.
- The model is conditioned on position and heading (Po et al. 2025), so it has to recall what a place looked like, not work out where the agent is.
- **Frame skip (1 or 2):** decide by looking at a few clips while writing the data loader.
- **Deferred until the stage 2 go/no-go:** checking how often clips revisit a view last seen more than W frames earlier. This only matters for stage 3.

## Model (≈49M parameters; DiT-S width with 18 layers)
- **Input:** pixel space with patch 8, so 64 patch tokens per frame. Each frame also gets R = 8 learned registers.
- **Size:** 18 layers, width 384, 6 heads, MLP ×4. Raised from 12 layers (33M) on 2026-12-03 so there are 9 cross-frame layers, which allows a finer register-layer ablation (the learning-rate sweep was run at 12 layers).
- **Layer types:** layers alternate between **F**, attention within one frame, and **X**, causal attention over the last W = 8 frames, computed in chunks of 4.
- **Positions:** 2D RoPE within a frame and temporal RoPE across frames. Registers get the temporal one only.
- **Conditioning:** the noise level plus position and heading pass through an MLP and enter via adaLN.

## Stages
| Stage | Layer pattern | Training | Question |
|---|---|---|---|
| 1. Standard | `FXFXFXFXFXFXFXFXFX` (9 full cross-frame layers) | from scratch, clips T = 32 | baseline |
| 2 (r2). VGGT-Ω ratio | `FXFXFXFRFXFXFXFRFX`: R at layers 8, 16 (2 of 9 = 22%) | from scratch, same settings | Q1 |
| 2 (r4). Register ablation | `FXFRFXFRFXFRFXFRFX`: R at layers 4, 8, 12, 16 (4 of 9 = 44%; contains the r2 set) | from scratch, same settings | Q1: how much cross-frame attention can be register-only |
| 3a. Register memory | as the chosen stage-2 variant; the R layers also attend to registers of **all** earlier frames in the clip | fine-tune from stage 2 on clips T = 128 | Q2 |
| 3b. Control | as stage 2, window only | the same fine-tune as 3a, same steps | isolates the memory effect |

F = within-frame attention; X = causal attention over all tokens of the last W frames; R = register-only cross-frame attention (only registers enter; patch tokens skip the layer, MLP included, so patches get 16 (r2) or 14 (r4) layers of compute instead of 18). No variant ends in an R layer, since the output is read from the patches.

### Evaluation for stages 1–2: standard quality metrics only
- **Fixed protocol:** 256 held-out clips, fixed seeds, EMA weights, 50 sampling steps. The model gets W = 8 real frames plus the true positions and headings, then generates 24 frames.
- **Primary metrics:**
  - validation loss, tracked throughout training;
  - PSNR, SSIM and LPIPS against ground truth, reported as curves over frames ahead, not just averages.
- **Secondary metrics:**
  - FVD (its features come from real-world action video, so it is less reliable on rendered 64×64 mazes);
  - FLOPs and wall-clock time per generated frame.

**Go/no-go after stage 2:** stage 2 must be within about 0.5 dB PSNR (or about 5% loss) of stage 1, and its samples must show correct maze motion.

**Optional diagnostic, deferred:** stage 2c makes the R layers within-frame (F) instead of register-only. Patches then have stage 1's depth but no register route across frames. Comparing stage 2 with 2c shows whether stage 2's registers carry information across frames. Run it only if stage 2 roughly matches stage 1 and that question matters.

### Stage 3 and later
- **Q2 metric:** PSNR/LPIPS on frames that revisit a view last seen more than W frames earlier, reported separately for same-pose and different-heading revisits. Frames showing new places must not get worse.
- **Only if 3a shows no gain:** run one extra fine-tune in which the R layers keep *all* earlier tokens. This separates "registers can't carry it" from "the data never rewarded memory".
- **Later analyses on trained models,** once there are models worth examining:
  - linear probes for position and heading from the registers;
  - swapping in another episode's past registers and measuring the drop on revisits;
  - register norms and attention-sink mass.

## Training recipe (from DFoT's public configs; Po et al. report none)
- **Optimiser:** AdamW, betas (0.9, 0.99), weight decay 1e-3.
- **Learning rate:** 3e-4, held constant after a 5k-step warmup, for every stage and variant. Chosen from the stage-1 sweep at 12 layers (1e-4 / 2e-4 / 3e-4, 5k steps each; results in `results/stage1_lr_sweep/`): 3e-4 learned fastest and had one transient loss spike near step 2k that self-corrected. A later linear cooldown to zero, applied identically to each model's final checkpoint, is an option for best-final-model numbers.
- **Other settings:**
  - gradient clipping at 1.0;
  - bf16;
  - EMA of weights 0.9999 (0.999 for short runs).
- **Diffusion:**
  - v-prediction;
  - cosine schedule with sigmoid loss weighting;
  - independent noise level per frame (diffusion forcing), plus Po et al.'s clean prefix (p = 0.5, covering more than half the clip);
  - conditioning dropout 0.1;
  - sampling with 50 DDIM steps.
- **Stage 3:** learning rate about 5e-5 with a 1k-step warmup. Stage 3 adds no new weights, so nothing is frozen.

## Compute and run plan (measured 12-03, A100-80GB, compiled)
- **Speed:** stage 1 at 18 layers takes 0.62 s/step with 59 GB peak memory (batch 64, 32-frame clips). The register variants are faster.
- **Long runs:** 50k steps each, a kept checkpoint every 10k with a quick evaluation, and a full evaluation at the end.
  - Runs: stage 1 (seeds 0 and 1), stage 2 r2, stage 2 r4.
  - Each runs on its own 1×A100 Thunder instance, all cloned from one snapshot: about 6.5–8.6 h each, all in parallel. (Thunder offers no multi-GPU A100-80GB instance type.)
- **Stability check for the register variants:** no separate 5k run. The first 5–10k steps of their long runs are watched with `scripts/monitor.py` and stopped if unstable.

## Caveats to state in the report
- Memory Maze is rendered and low-detail. Success shows that registers can carry compact scene state, not that they preserve fine natural-video detail.
- Memory is only learned and tested for distances up to the training clip length T.
- At about 32M parameters, absolute quality is below Po et al.'s 200M models. The comparisons between variants are what count.

## References
- **Po et al. 2025**, arXiv 2505.20171: the template for setup, conditioning and the clean prefix.
- **DFoT**, github.com/kwsong0113/diffusion-forcing-transformer: the training recipe.
- **VGGT-Ω**, arXiv 2605.15195: register attention.
- **Starodubcev et al.**, arXiv 2605.16147: registers in pixel-space DiTs.
- **WorldWeaver**, arXiv 2607.21594: recurrent world-state registers.
