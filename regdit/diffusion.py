"""Diffusion-forcing objective and sampler (continuous-time cosine schedule, v-prediction).

Noise level u in [0, 1] per frame (0 = clean): x_u = alpha(u) x0 + sigma(u) eps with alpha = cos(pi u / 2),
sigma = sin(pi u / 2); v = alpha eps - sigma x0. Training samples u independently per frame (diffusion forcing);
with probability `p_prefix` a random prefix longer than half the clip is kept clean and excluded from the loss
(Po et al. 2025). Loss weighting "sigmoid" is the epsilon-space sigmoid weighting sigmoid(b - logSNR) used by
DFoT's Minecraft config (b = -1); "v" is plain v-MSE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def alpha_sigma(u: torch.Tensor):
    return torch.cos(0.5 * math.pi * u), torch.sin(0.5 * math.pi * u)


@dataclass
class DiffusionConfig:
    p_prefix: float = 0.5
    loss_weighting: str = "sigmoid"    # "sigmoid" | "v"
    sigmoid_bias: float = -1.0
    cond_dropout: float = 0.1


def sample_levels(B: int, T: int, p_prefix: float, device) -> tuple:
    """Per-frame noise levels (B, T) and a loss mask (B, T)."""
    u = torch.rand(B, T, device=device)
    loss_mask = torch.ones(B, T, device=device)
    if p_prefix > 0 and T > 2:
        use = torch.rand(B, device=device) < p_prefix
        lo = T // 2 + 1
        L = torch.randint(lo, T, (B,), device=device)                      # prefix length in [T/2+1, T-1]
        pre = (torch.arange(T, device=device)[None] < L[:, None]) & use[:, None]
        u = torch.where(pre, torch.zeros_like(u), u)
        loss_mask = (~pre).float()
    return u, loss_mask


def training_loss(model, x0: torch.Tensor, cond: torch.Tensor, dcfg: DiffusionConfig) -> dict:
    """x0: (B, T, C, H, W) clean frames in [-1, 1]; cond: (B, T, cond_dim)."""
    B, T = x0.shape[:2]
    u, mask = sample_levels(B, T, dcfg.p_prefix, x0.device)
    a, s = [z[..., None, None, None] for z in alpha_sigma(u)]
    eps = torch.randn_like(x0)
    x_t = a * x0 + s * eps
    drop = torch.rand(B, device=x0.device) < dcfg.cond_dropout
    v_hat = model(x_t, u, cond, drop_cond=drop)
    v = a * eps - s * x0
    err = ((v_hat.float() - v.float()) ** 2).mean((2, 3, 4))                 # (B, T)
    if dcfg.loss_weighting == "sigmoid":
        a2, s2 = alpha_sigma(u)
        logsnr = 2 * (torch.log(a2.clamp_min(1e-6)) - torch.log(s2.clamp_min(1e-6)))
        w = torch.sigmoid(dcfg.sigmoid_bias - logsnr) * a2 ** 2               # eps-space weight on v-error
    else:
        w = torch.ones_like(u)
    loss = (err * w * mask).sum() / mask.sum().clamp_min(1)
    return dict(loss=loss, v_mse=(err * mask).sum() / mask.sum().clamp_min(1),
                frame_err=err.detach(), frame_u=u.detach(), frame_mask=mask.detach())


def fixed_level_vmse(model, x0: torch.Tensor, cond: torch.Tensor, u_level: float, n_ctx: int,
                     seed: int = 0) -> torch.Tensor:
    """v-MSE per clip (B,) when the first n_ctx frames are clean and every later frame has noise level u_level:
    how well the model predicts unseen frames given clean context, at one noise level."""
    B, T = x0.shape[:2]
    u = torch.full((B, T), float(u_level), device=x0.device)
    u[:, :n_ctx] = 0.0
    a, s = [z[..., None, None, None] for z in alpha_sigma(u)]
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(x0.shape, generator=g).to(x0.device, x0.dtype)
    v_hat = model(a * x0 + s * eps, u, cond)
    err = ((v_hat.float() - (a * eps - s * x0).float()) ** 2).mean((2, 3, 4))
    return err[:, n_ctx:].mean(1)


@torch.no_grad()
def generate(model, context: torch.Tensor, cond: torch.Tensor, n_new: int, steps: int = 50,
             guidance: float = 1.0, seed: int = 0) -> torch.Tensor:
    """Autoregressive frame-by-frame DDIM sampling. context: (B, C0, C, H, W) clean frames; cond: (B, C0+n_new, d).
    Returns (B, n_new, C, H, W) generated frames."""
    B, C0 = context.shape[:2]
    g = torch.Generator().manual_seed(seed)                               # CPU generator: works on any device
    frames = context
    us = torch.linspace(1.0, 0.0, steps + 1, device=context.device)
    out = []
    for i in range(n_new):
        T = C0 + i + 1
        x = torch.randn(frames.shape[:1] + frames.shape[2:], generator=g).to(context.device)
        for k in range(steps):
            u, u_next = us[k], us[k + 1]
            seq = torch.cat([frames, x[:, None]], 1)
            lv = torch.zeros(B, T, device=context.device)
            lv[:, -1] = u
            v = model(seq, lv, cond[:, :T])[:, -1].float()
            if guidance != 1.0:
                v0 = model(seq, lv, cond[:, :T], drop_cond=torch.ones(B, dtype=torch.bool, device=x.device))
                v = v0[:, -1].float() + guidance * (v - v0[:, -1].float())
            a, s = alpha_sigma(u)
            an, sn = alpha_sigma(u_next)
            x0 = a * x - s * v
            ep = s * x + a * v
            x = an * x0 + sn * ep
        x = x.clamp(-1, 1)
        out.append(x)
        frames = torch.cat([frames, x[:, None]], 1)
    return torch.stack(out, 1)
