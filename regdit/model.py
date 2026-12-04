"""Causal video DiT with per-frame registers and three attention-layer types.

Tokens: every frame has P = (64/patch)^2 patch tokens followed by R learned register tokens (N = P + R per frame).
Layer types (one letter per block in `pattern`):
  F  within-frame attention over the frame's N tokens.
  X  causal cross-frame attention over all tokens of the last `window` frames (frame i sees frames i-W+1..i).
  R  register-only cross-frame attention (VGGT-Ω style): only register tokens enter; patch tokens skip the
     whole block (attention and MLP). Registers of frame i see registers of the last `window` frames, or of all
     earlier frames when `register_memory="all"` (stage 3a), or of the last N frames when it is a number N.
Positions: axial rotary embeddings over (time, row, col); registers get time only (no spatial rotation).
Conditioning: per frame, embedding of the noise level plus an MLP of the pose (x, y, cos, sin heading), applied by
adaLN-Zero to every token of that frame. Output: v-prediction for patch tokens.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiTConfig:
    img: int = 64
    patch: int = 8
    channels: int = 3
    dim: int = 384
    heads: int = 6
    mlp_ratio: float = 4.0
    pattern: str = "FXFXFXFXFXFXFXFXFX"   # stage 1 (18 layers); stage 2: configs/stage2_r2.yaml, stage2_r4.yaml
    registers: int = 8
    window: int = 8
    register_memory: str = "window"    # "window" | "all" | an int N: R layers see the registers of the last N frames
    cond_dim: int = 4
    cond_dropout: float = 0.1
    x_attention: str = "window"        # "window" (computed per frame window) | "mask" (reference: full masked)

    @property
    def grid(self) -> int:
        return self.img // self.patch

    @property
    def n_patches(self) -> int:
        return self.grid ** 2


# ----------------------------------------------------------------------------- positions
def rope_tables(cfg: DiTConfig, T: int, device) -> tuple:
    """cos/sin of shape (T, N, head_dim/2) for axial rotary embeddings over (t, row, col)."""
    hd = cfg.dim // cfg.heads
    half = hd // 2
    ns = (half - max(2, half // 4)) // 2                                 # rotation pairs per spatial axis
    nt = half - 2 * ns                                                   # rotation pairs for time
    freqs = lambda n: 1.0 / (100.0 ** (torch.arange(n, device=device, dtype=torch.float32) / max(n, 1)))
    g = cfg.grid
    t = torch.arange(T, device=device, dtype=torch.float32)
    rows = torch.arange(g, device=device, dtype=torch.float32).repeat_interleave(g)
    cols = torch.arange(g, device=device, dtype=torch.float32).repeat(g)
    P, R = cfg.n_patches, cfg.registers
    ang_t = t[:, None, None] * freqs(nt)[None, None, :]                  # (T, 1, nt)
    ang_t = ang_t.expand(T, P + R, nt)
    ang_r = torch.cat([rows[:, None] * freqs(ns), torch.zeros(R, ns, device=device)], 0)   # (N, ns)
    ang_c = torch.cat([cols[:, None] * freqs(ns), torch.zeros(R, ns, device=device)], 0)
    ang_s = torch.cat([ang_r, ang_c], -1)[None].expand(T, P + R, 2 * ns)
    ang = torch.cat([ang_t, ang_s], -1)                                  # (T, N, half)
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, L, D); cos/sin: (L, D/2) -> rotate pairs (x[..., :D/2], x[..., D/2:])."""
    x1, x2 = x.chunk(2, -1)
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


# ----------------------------------------------------------------------------- masks
def register_window(cfg) -> Optional[int]:
    """How many frames back (including the current one) R layers see registers: cfg.window for "window", None (all
    earlier frames) for "all", or an explicit number of frames (e.g. 16, given as int or digit string)."""
    rm = cfg.register_memory
    if rm == "all":
        return None
    if rm == "window":
        return cfg.window
    n = int(rm)
    assert n >= 1, rm
    return n


def frame_window_mask(frame_idx: torch.Tensor, window: Optional[int]) -> torch.Tensor:
    """Boolean (L, L) mask, True = may attend: key frame <= query frame (and within `window` frames)."""
    q, k = frame_idx[:, None], frame_idx[None, :]
    m = k <= q
    if window is not None:
        m &= (q - k) < window
    return m


# ----------------------------------------------------------------------------- blocks
def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.qn = nn.LayerNorm(dim // heads, elementwise_affine=False)   # QK-norm for stability
        self.kn = nn.LayerNorm(dim // heads, elementwise_affine=False)

    def forward(self, x, cos, sin, mask=None, frame_window=None):
        """x: (B, L, D). With frame_window=(T, N, W), x holds T frames of N tokens (frame-major) and each frame
        attends to the tokens of its last W frames only, computed window by window (same result as a
        frame-causal window mask, without materialising the (L, L) attention)."""
        B, L, D = x.shape
        H, Dh = self.heads, D // self.heads
        q, k, v = self.qkv(x).view(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4)        # (B, H, L, Dh)
        q, k = apply_rope(self.qn(q), cos, sin), apply_rope(self.kn(k), cos, sin)
        if frame_window is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return self.proj(out.transpose(1, 2).reshape(B, L, D))
        T, N, W = frame_window
        W = min(W, T)
        qf = q.view(B, H, T, N, Dh).permute(0, 2, 1, 3, 4).reshape(B * T, H, N, Dh)

        def windows(z):                                                           # (B*T, H, W*N, Dh)
            z = F.pad(z.view(B, H, T, N, Dh), (0, 0, 0, 0, W - 1, 0))             # W-1 empty frames in front
            z = z.unfold(2, W, 1)                                                 # (B, H, T, N, Dh, W)
            return z.permute(0, 2, 1, 5, 3, 4).reshape(B * T, H, W * N, Dh)

        t = torch.arange(T, device=x.device)
        valid = (t[:, None] - (W - 1) + torch.arange(W, device=x.device)[None]) >= 0   # (T, W): not padding
        m = valid[:, :, None].expand(T, W, N).reshape(T, 1, 1, W * N).repeat(B, 1, 1, 1)
        out = F.scaled_dot_product_attention(qf, windows(k), windows(v), attn_mask=m)  # (B*T, H, N, Dh)
        out = out.view(B, T, H, N, Dh).permute(0, 1, 3, 2, 4).reshape(B, L, D)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, cfg: DiTConfig, kind: str):
        super().__init__()
        self.kind = kind
        d = cfg.dim
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(d, cfg.heads)
        h = int(d * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(approximate="tanh"), nn.Linear(h, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c, cos, sin, mask=None, frame_window=None, per_frame=False):
        """x: (B, T, n, D) tokens grouped by frame; c: (B, T, D) per-frame conditioning (modulation is computed
        once per frame and broadcast to its tokens); cos/sin: (T*n, D/2) or (n, D/2) when per_frame.
        per_frame=True attends within each frame; otherwise over the flattened (T*n) sequence."""
        B, T, n, D = x.shape
        s1, sc1, g1, s2, sc2, g2 = self.ada(c)[:, :, None].chunk(6, -1)            # each (B, T, 1, D)
        h = modulate(self.norm1(x), s1, sc1)
        if per_frame:
            a = self.attn(h.reshape(B * T, n, D), cos, sin).view(B, T, n, D)
        else:
            a = self.attn(h.reshape(B, T * n, D), cos, sin, mask, frame_window).view(B, T, n, D)
        x = x + g1 * a
        return x + g2 * self.mlp(modulate(self.norm2(x), s2, sc2))


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t in [0, 1] -> sinusoidal features (..., dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = (t.float() * 1000.0)[..., None] * freqs
    return torch.cat([a.cos(), a.sin()], -1)


# ----------------------------------------------------------------------------- model
class VideoDiT(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        d, p = cfg.dim, cfg.patch
        self.patch_in = nn.Linear(cfg.channels * p * p, d)
        self.registers = nn.Parameter(torch.randn(cfg.registers, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.c_mlp = nn.Sequential(nn.Linear(cfg.cond_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.null_cond = nn.Parameter(torch.zeros(cfg.cond_dim))
        self.blocks = nn.ModuleList([Block(cfg, k) for k in cfg.pattern])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.patch_out = nn.Linear(d, cfg.channels * p * p)
        for m in (self.ada_out[1], self.patch_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    # patches <-> frames
    def patchify(self, x):                      # (B, T, C, H, W) -> (B, T, P, C*p*p)
        B, T, C, H, W = x.shape
        p, g = self.cfg.patch, self.cfg.grid
        return x.view(B, T, C, g, p, g, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, T, g * g, C * p * p)

    def unpatchify(self, y):                    # (B, T, P, C*p*p) -> (B, T, C, H, W)
        B, T = y.shape[:2]
        p, g, C = self.cfg.patch, self.cfg.grid, self.cfg.channels
        return y.view(B, T, g, g, C, p, p).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, T, C, g * p, g * p)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor,
                drop_cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x_t: (B, T, C, H, W) noisy frames; t: (B, T) noise level in [0, 1] (0 = clean); cond: (B, T, cond_dim).
        drop_cond: optional (B,) bool, replace the pose with a learned null (classifier-free guidance).
        Returns v-prediction (B, T, C, H, W)."""
        cfg = self.cfg
        B, T = x_t.shape[:2]
        P, R = cfg.n_patches, cfg.registers
        N = P + R
        if drop_cond is not None:
            cond = torch.where(drop_cond[:, None, None], self.null_cond.to(cond.dtype).expand_as(cond), cond)
        c = self.t_mlp(timestep_embedding(t, 256)) + self.c_mlp(cond)          # (B, T, D)
        tok = torch.cat([self.patch_in(self.patchify(x_t)),
                         self.registers[None, None].expand(B, T, R, cfg.dim)], 2)   # (B, T, N, D)
        cos, sin = rope_tables(cfg, T, x_t.device)                              # (T, N, half)
        fidx = torch.arange(T, device=x_t.device)
        m_x = frame_window_mask(fidx.repeat_interleave(N), cfg.window) if cfg.x_attention == "mask" else None
        fw = (T, N, cfg.window) if cfg.x_attention == "window" else None
        m_r = frame_window_mask(fidx.repeat_interleave(R), register_window(cfg))
        for blk in self.blocks:
            if blk.kind == "F":                       # relative time is 0 within a frame: frame 0's table
                tok = blk(tok, c, cos[0], sin[0], per_frame=True)
            elif blk.kind == "X":
                tok = blk(tok, c, cos.reshape(T * N, -1), sin.reshape(T * N, -1), m_x, fw)
            elif blk.kind == "R":
                reg = blk(tok[:, :, P:].contiguous(), c, cos[:, P:].reshape(T * R, -1),
                          sin[:, P:].reshape(T * R, -1), m_r)
                tok = torch.cat([tok[:, :, :P], reg], 2)
            else:
                raise ValueError(blk.kind)
        h = tok[:, :, :P]
        sh, sc = self.ada_out(c[:, :, None]).chunk(2, -1)
        out = self.patch_out(modulate(self.norm_out(h), sh, sc))
        return self.unpatchify(out)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
