"""Analytic forward FLOPs (multiply-add = 2 FLOPs) to denoise one new frame for one sampling step, given a context
of `context_frames` earlier frames. Counts linear layers and attention scores/values; ignores norms, RoPE and the
per-frame conditioning MLPs (negligible). With register_memory="all", R layers attend to all earlier registers."""
from .model import DiTConfig


def flops_per_frame(cfg: DiTConfig, context_frames: int) -> float:
    d, P, R = cfg.dim, cfg.n_patches, cfg.registers
    N = P + R
    lin = 2 * (4 * d * d + 2 * d * int(d * cfg.mlp_ratio))        # qkv + proj + MLP, per token
    w = min(cfg.window, context_frames + 1)
    total = 2 * P * cfg.channels * cfg.patch ** 2 * d * 2          # patch in / out
    for k in cfg.pattern:
        if k == "F":
            total += N * (lin + 4 * N * d)
        elif k == "X":
            total += N * (lin + 4 * w * N * d)
        elif k == "R":
            ctx = (context_frames + 1) if cfg.register_memory == "all" else w
            total += R * (lin + 4 * ctx * R * d)
    return float(total)
