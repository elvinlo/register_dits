"""Inference-only diagnostics of trained models (see notes/diagnostics_plan.md).

- traced_forward: the same computation as VideoDiT.forward, but with explicit attention over boolean masks, so that
  attention weights can be summarised (D1) and attention paths can be cut (D3).
- register_features: per-layer register and patch means from the real forward, read with hooks (D2).
- ridge_r2: closed-form ridge probe with lambda chosen on a group-wise split, scored by R^2 on held-out data.
"""
import math
from typing import Callable, Dict, Iterable, Optional

import torch
import torch.nn.functional as F

from .diffusion import alpha_sigma
from .model import VideoDiT, apply_rope, modulate, register_window, rope_tables, timestep_embedding

CUTS = ("r_past", "x_past_reg", "x_past_patch", "r_skip", "r_swap", "x_swap")
# r_past / x_past_*: remove those keys (attention renormalises over the rest). r_skip: R blocks are identity.
# r_swap / x_swap: keys and values of PAST frames come from another clip of the batch (rolled by one), so the past
# looks normal but carries the wrong content; own-frame keys are unchanged.
GROUPS = ("noisy_patch", "noisy_reg", "clean_patch", "clean_reg")     # query groups for attention statistics


# ----------------------------------------------------------------------------- traced forward
def _attend(attn, x, cos, sin, allow, on_probs: Optional[Callable] = None, swap=None):
    """Explicit softmax attention. x: (B, L, D); allow: (L, L) bool, True = may attend. swap: optional (L, L) bool;
    for those (query, key) pairs the key and value come from the next clip in the batch."""
    B, L, D = x.shape
    H, Dh = attn.heads, D // attn.heads
    q, k, v = attn.qkv(x).view(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4)
    q, k = apply_rope(attn.qn(q), cos, sin), apply_rope(attn.kn(k), cos, sin)
    s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(Dh)
    if swap is None:
        p = s.masked_fill(~allow, float("-inf")).softmax(-1)                 # (B, H, L, L)
        out = p.to(v.dtype) @ v
    else:
        ks, vs = k.roll(1, 0), v.roll(1, 0)
        s2 = (q.float() @ ks.float().transpose(-1, -2)) / math.sqrt(Dh)
        pp = torch.cat([s.masked_fill(~(allow & ~swap), float("-inf")),
                        s2.masked_fill(~(allow & swap), float("-inf"))], -1).softmax(-1)
        out = pp[..., :L].to(v.dtype) @ v + pp[..., L:].to(v.dtype) @ vs
        p = pp[..., :L] + pp[..., L:]
    if on_probs is not None:
        on_probs(p)
    return attn.proj(out.transpose(1, 2).reshape(B, L, D))


def _block(blk, x, c, cos, sin, allow, on_probs=None, swap=None):
    B, T, n, D = x.shape
    s1, sc1, g1, s2, sc2, g2 = blk.ada(c)[:, :, None].chunk(6, -1)
    h = modulate(blk.norm1(x), s1, sc1)
    a = _attend(blk.attn, h.reshape(B, T * n, D), cos, sin, allow, on_probs, swap).view(B, T, n, D)
    x = x + g1 * a
    return x + g2 * blk.mlp(modulate(blk.norm2(x), s2, sc2))


def layer_masks(cfg, T: int, device, cuts: Iterable[str] = ()) -> Dict[str, torch.Tensor]:
    """Boolean (L, L) masks for F and X layers (L = T*N tokens, frame-major) and R layers (L = T*R registers)."""
    cuts = set(cuts)
    assert cuts <= set(CUTS), cuts
    P, R = cfg.n_patches, cfg.registers
    N = P + R
    f = torch.arange(T, device=device).repeat_interleave(N)
    reg = (torch.arange(N, device=device) >= P).repeat(T)
    fq, fk = f[:, None], f[None, :]
    x = (fk <= fq) & ((fq - fk) < cfg.window)
    past = fk < fq
    if "x_past_reg" in cuts:
        x &= ~(past & reg[None, :])
    if "x_past_patch" in cuts:
        x &= ~(past & ~reg[None, :])
    fr = torch.arange(T, device=device).repeat_interleave(R)
    r = fr[None, :] <= fr[:, None]
    rw = register_window(cfg)
    if rw is not None:
        r &= (fr[:, None] - fr[None, :]) < rw
    if "r_past" in cuts:
        r &= fr[None, :] == fr[:, None]
    out = dict(F=fq == fk, X=x, R=r)
    if "x_swap" in cuts:
        out["X_swap"] = past
    if "r_swap" in cuts:
        out["R_swap"] = fr[None, :] < fr[:, None]
    return out


def traced_forward(model: VideoDiT, x_t, t, cond, cuts: Iterable[str] = (),
                   on_probs: Optional[Callable] = None):
    """VideoDiT.forward with explicit masked attention. cuts: subset of CUTS. on_probs(layer_index, kind, p) is called
    with each layer's attention probabilities p (B, H, L, L). Returns the v-prediction (B, T, C, H, W)."""
    cfg = model.cfg
    B, T = x_t.shape[:2]
    P, R = cfg.n_patches, cfg.registers
    N = P + R
    c = model.t_mlp(timestep_embedding(t, 256)) + model.c_mlp(cond)
    tok = torch.cat([model.patch_in(model.patchify(x_t)), model.registers[None, None].expand(B, T, R, cfg.dim)], 2)
    cos, sin = rope_tables(cfg, T, x_t.device)
    masks = layer_masks(cfg, T, x_t.device, cuts)
    cos_f, sin_f = cos[0].repeat(T, 1), sin[0].repeat(T, 1)                   # relative time 0 within a frame
    for i, blk in enumerate(model.blocks):
        hook = (lambda p, i=i, k=blk.kind: on_probs(i, k, p)) if on_probs else None
        if blk.kind == "F":
            tok = _block(blk, tok, c, cos_f, sin_f, masks["F"], hook)
        elif blk.kind == "X":
            tok = _block(blk, tok, c, cos.reshape(T * N, -1), sin.reshape(T * N, -1), masks["X"], hook,
                         masks.get("X_swap"))
        elif "r_skip" in set(cuts):
            continue
        else:
            reg = _block(blk, tok[:, :, P:].contiguous(), c, cos[:, P:].reshape(T * R, -1),
                         sin[:, P:].reshape(T * R, -1), masks["R"], hook, masks.get("R_swap"))
            tok = torch.cat([tok[:, :, :P], reg], 2)
    h = tok[:, :, :P]
    sh, sc = model.ada_out(c[:, :, None]).chunk(2, -1)
    return model.unpatchify(model.patch_out(modulate(model.norm_out(h), sh, sc)))


# ----------------------------------------------------------------------------- D1: attention statistics
class AttentionStats:
    """Accumulates, per layer, the attention mass from each query group (GROUPS) to keys binned by
    (frame distance d = 0..T-1) x (key type: 0 patch, 1 register). Result: (H, len(GROUPS), T, 2) per layer,
    averaged over clips and the queries of each group. Noisy = frames with noise level > 0; clean = noiseless frames
    with a full window behind them (frame >= window - 1)."""

    def __init__(self, cfg, T: int, levels: torch.Tensor):
        self.cfg, self.T = cfg, T
        self.sum: Dict[int, torch.Tensor] = {}
        self.count: Dict[int, torch.Tensor] = {}
        self.kinds: Dict[int, str] = {}
        self.noisy = levels > 0                                                # (T,) per-frame noise flags
        self.full = torch.arange(T, device=levels.device) >= cfg.window - 1

    def _layout(self, kind, device):
        P, R, T = self.cfg.n_patches, self.cfg.registers, self.T
        n = R if kind == "R" else P + R
        f = torch.arange(T, device=device).repeat_interleave(n)
        reg = torch.ones(T * n, dtype=torch.bool, device=device) if kind == "R" else \
            (torch.arange(n, device=device) >= P).repeat(T)
        return f, reg

    def __call__(self, i: int, kind: str, p: torch.Tensor):
        B, H, L, _ = p.shape
        f, reg = self._layout(kind, p.device)
        d = (f[:, None] - f[None, :]).clamp(0, self.T - 1)                    # (L, L); masked pairs have p = 0
        cat = (d * 2 + reg[None, :].long())                                  # key bin per (query, key)
        mass = torch.zeros(B, H, L, 2 * self.T, device=p.device)
        mass.scatter_add_(-1, cat.expand(B, H, L, L), p.float())
        mass = mass.sum(0)                                                    # (H, L, 2T) summed over clips
        noisy, full = self.noisy.to(p.device)[f], self.full.to(p.device)[f]
        groups = [noisy & ~reg, noisy & reg, ~noisy & full & ~reg, ~noisy & full & reg]
        s = torch.stack([mass[:, g].sum(1) for g in groups], 1)               # (H, G, 2T)
        cnt = torch.tensor([float(g.sum()) * B for g in groups], device=p.device)
        self.sum[i] = self.sum.get(i, 0) + s.view(H, len(GROUPS), self.T, 2).cpu()
        self.count[i] = self.count.get(i, 0) + cnt.cpu()
        self.kinds[i] = kind

    def result(self) -> Dict[int, torch.Tensor]:
        return {i: self.sum[i] / self.count[i].clamp(min=1)[None, :, None, None] for i in sorted(self.sum)}


# ----------------------------------------------------------------------------- D3: interventions
@torch.no_grad()
def cut_vmse(model, x0, cond, u_level: float, n_ctx: int, cuts=(), seed: int = 0) -> torch.Tensor:
    """fixed_level_vmse (clean context, later frames at noise u_level) with attention paths cut. Returns (B,)."""
    B, T = x0.shape[:2]
    u = torch.full((B, T), float(u_level), device=x0.device)
    u[:, :n_ctx] = 0.0
    a, s = [z[..., None, None, None] for z in alpha_sigma(u)]
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(x0.shape, generator=g).to(x0.device, x0.dtype)
    v_hat = traced_forward(model, a * x0 + s * eps, u, cond, cuts)
    err = ((v_hat.float() - (a * eps - s * x0).float()) ** 2).mean((2, 3, 4))
    return err[:, n_ctx:].mean(1)


# ----------------------------------------------------------------------------- D2: features and probes
@torch.no_grad()
def register_features(model: VideoDiT, x0, cond, frames) -> Dict[str, torch.Tensor]:
    """Clean clips through the real forward. Returns 'reg' and 'patch': (B, len(frames), n_layers + 1, D) means over
    the registers / patches of the chosen frames, at the input (layer 0) and after every block."""
    cfg = model.cfg
    P = cfg.n_patches
    fr = torch.as_tensor(frames, device=x0.device)
    state = {}
    outs_reg, outs_patch = [], []

    def grab(tok_patch, tok_reg):
        outs_patch.append(tok_patch[:, fr].float().mean(2))
        outs_reg.append(tok_reg[:, fr].float().mean(2) if tok_reg is not None else None)

    def pre(mod, args):                                                       # input tokens of block 0
        tok = args[0]
        grab(tok[:, :, :P], tok[:, :, P:] if cfg.registers else None)
        state["patch"] = tok[:, :, :P]

    def post(mod, args, out):
        if mod.kind == "R":                                                   # R blocks return registers only
            grab(state["patch"], out)
        else:
            state["patch"] = out[:, :, :P]
            grab(out[:, :, :P], out[:, :, P:] if cfg.registers else None)

    hs = [model.blocks[0].register_forward_pre_hook(pre)] + [b.register_forward_hook(post) for b in model.blocks]
    try:
        model(x0, torch.zeros(x0.shape[:2], device=x0.device), cond)
    finally:
        for h in hs:
            h.remove()
    res = dict(patch=torch.stack(outs_patch, 2))
    if cfg.registers:
        res["reg"] = torch.stack(outs_reg, 2)
    return res


def thumbnails(x0: torch.Tensor, size: int = 8) -> torch.Tensor:
    """(B, T, C, H, W) in [-1, 1] -> (B, T, C*size*size) average-pooled."""
    B, T = x0.shape[:2]
    return F.adaptive_avg_pool2d(x0.flatten(0, 1).float(), size).view(B, T, -1)


def relative_pose(cond: torch.Tensor, t: int, k: int) -> torch.Tensor:
    """cond (B, T, 4) = (x, y, dir_x, dir_y). Pose of frame t-k relative to frame t: (forward, left, cos, sin) of the
    displacement and heading change in frame t's egocentric coordinates. k = 0 returns the absolute pose."""
    if k == 0:
        return cond[:, t].float()
    p, d = cond[:, t, :2].float(), cond[:, t, 2:].float()
    dp = cond[:, t - k, :2].float() - p
    dk = cond[:, t - k, 2:].float()
    fwd = (dp * d).sum(-1)
    left = d[:, 0] * dp[:, 1] - d[:, 1] * dp[:, 0]
    c = (dk * d).sum(-1)
    s = d[:, 0] * dk[:, 1] - d[:, 1] * dk[:, 0]
    return torch.stack([fwd, left, c, s], -1)


def ridge_r2(Xtr, Ytr, gtr, Xte, Yte, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0), seed: int = 0) -> dict:
    """Ridge probe. Features are standardized with training statistics and targets per dimension, so R^2 weights every
    target dimension equally. lambda (relative to the number of samples) is chosen on a group-wise 80/20 split of the
    training set (gtr: group id per sample, e.g. clip index), then the probe is refit on all training data.
    Returns dict(r2=test R^2, lam=chosen lambda, r2_val=validation R^2 at that lambda)."""
    Xtr, Ytr, Xte, Yte = [z.double() for z in (Xtr, Ytr, Xte, Yte)]
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
    ym, ys = Ytr.mean(0), Ytr.std(0).clamp(min=1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Ytr, Yte = (Ytr - ym) / ys, (Yte - ym) / ys

    def fit_eval(Xa, Ya, Xb, Yb):
        n, dim = Xa.shape
        xm, yma = Xa.mean(0), Ya.mean(0)
        Xa, Ya, Xb = Xa - xm, Ya - yma, Xb - xm
        evals, evecs = torch.linalg.eigh(Xa.T @ Xa)
        proj = evecs.T @ (Xa.T @ Ya)
        out = []
        for lam in lams:
            W = evecs @ (proj / (evals + lam * n)[:, None])
            pred = Xb @ W + yma
            out.append(1 - ((pred - Yb) ** 2).sum() / ((Yb - Yb.mean(0)) ** 2).sum())
        return torch.stack(out)

    g = torch.as_tensor(gtr)
    ug = torch.unique(g)
    perm = ug[torch.randperm(len(ug), generator=torch.Generator().manual_seed(seed))]
    val_groups = perm[: max(1, len(ug) // 5)]
    is_val = torch.isin(g, val_groups).to(Xtr.device)
    r2v = fit_eval(Xtr[~is_val], Ytr[~is_val], Xtr[is_val], Ytr[is_val])
    j = int(r2v.argmax())
    r2t = fit_eval(Xtr, Ytr, Xte, Yte)[j]
    return dict(r2=float(r2t), lam=lams[j], r2_val=float(r2v[j]))
