import torch

from regdit.diagnostics import (GROUPS, AttentionStats, cut_vmse, register_features, relative_pose, ridge_r2,
                                traced_forward)
from regdit.model import DiTConfig, VideoDiT
from tests.test_model import inputs, run, small


def small_with(pattern, **kw):
    """tests.test_model.small, but any DiTConfig field (including registers) can be overridden."""
    torch.manual_seed(0)
    cfg = DiTConfig(**{**dict(img=32, patch=8, dim=64, heads=2, registers=4, window=3, pattern=pattern), **kw})
    m = VideoDiT(cfg).eval()
    for p in m.parameters():
        if p.dim() > 0 and torch.count_nonzero(p) == 0:
            torch.nn.init.normal_(p, std=0.05)
    return m


def test_traced_matches_model():
    """With nothing cut, the explicit-attention forward equals VideoDiT.forward for every layer type and setting."""
    for pat, kw in [("FXFRFX", {}), ("FRFRFR", {}), ("FXFRFX", dict(register_memory="all")), ("FXFX", dict(registers=0))]:
        m = small_with(pat, **kw)
        x, t, c = inputs(T=6, B=2)
        with torch.no_grad():
            d = (traced_forward(m, x, t, c) - run(m, x, t, c)).abs().max().item()
        assert d < 1e-4, (pat, kw, d)


def test_cuts_isolate_frames():
    """Cutting every cross-frame path makes each frame's output independent of earlier frames;
    cutting only some paths does not."""
    m = small("FXFRFX")
    x, t, c = inputs(T=6)
    x2 = x.clone()
    x2[:, :3] += 1.0                                          # change frames 0-2 only
    with torch.no_grad():
        allc = ("r_past", "x_past_reg", "x_past_patch")
        d_all = (traced_forward(m, x, t, c, allc) - traced_forward(m, x2, t, c, allc))[:, 3:].abs().max()
        d_some = (traced_forward(m, x, t, c, ("r_past",)) - traced_forward(m, x2, t, c, ("r_past",)))[:, 3:].abs().max()
    assert d_all < 1e-5 and d_some > 1e-3


def test_attention_stats_are_distributions():
    m = small("FXFR")
    T = 5
    x, _, c = inputs(T=T, B=2)
    t = torch.zeros(2, T)
    t[:, -1] = 0.5
    st = AttentionStats(m.cfg, T, t[0])
    with torch.no_grad():
        traced_forward(m, x, t, c, on_probs=st)
    res = st.result()
    assert set(st.kinds.values()) == {"F", "X", "R"}
    for i, r in res.items():                                   # (H, G, T, 2): mass sums to 1 per non-empty group
        tot = r.sum((2, 3))
        kind = st.kinds[i]
        for gi, g in enumerate(GROUPS):
            if kind == "R" and g.endswith("patch"):
                assert torch.all(tot[:, gi] == 0)
            else:
                assert torch.allclose(tot[:, gi], torch.ones_like(tot[:, gi]), atol=1e-4), (i, g)
        if kind == "F":                                        # within-frame: all mass at distance 0
            assert torch.all(r[:, :, 1:] == 0)
        if kind == "X":                                        # window 3: nothing beyond distance 2
            assert torch.all(r[:, :, 3:] == 0)


def test_cut_vmse_runs():
    m = small("FXFR")
    x, _, c = inputs(T=5, B=2)
    base = cut_vmse(m, x.clamp(-1, 1), c, 0.5, 3)
    cut = cut_vmse(m, x.clamp(-1, 1), c, 0.5, 3, ("x_past_patch",))
    assert base.shape == (2,) and not torch.allclose(base, cut)


def test_register_features_shapes():
    m = small("FXFR")
    x, _, c = inputs(T=6, B=2)
    f = register_features(m, x, c, frames=[3, 5])
    assert f["reg"].shape == (2, 2, 5, 64) and f["patch"].shape == (2, 2, 5, 64)
    assert torch.allclose(f["patch"][:, :, 3], f["patch"][:, :, 4])      # an R block leaves patches unchanged


def test_relative_pose():
    cond = torch.tensor([[[-1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]])
    assert torch.allclose(relative_pose(cond, 1, 1), torch.tensor([[-1.0, 0.0, 1.0, 0.0]]))
    # frame 2 faces +y; frame 0 is at -x (to the agent's left) and faced +x (90 degrees to the right)
    assert torch.allclose(relative_pose(cond, 2, 2), torch.tensor([[0.0, 1.0, 0.0, -1.0]]))
    assert torch.allclose(relative_pose(cond, 2, 0), cond[:, 2])


def test_ridge_r2():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(600, 20, generator=g)
    W = torch.randn(20, 3, generator=g)
    Y = X @ W + 0.01 * torch.randn(600, 3, generator=g)
    groups = torch.arange(600) // 4
    good = ridge_r2(X[:400], Y[:400], groups[:400], X[400:], Y[400:])
    bad = ridge_r2(X[:400], torch.randn(400, 3, generator=g), groups[:400], X[400:], torch.randn(200, 3, generator=g))
    assert good["r2"] > 0.99 and bad["r2"] < 0.1


def test_swap_and_skip():
    """Swapping the past with an identical clip changes nothing; with a different clip it changes later frames only.
    r_skip makes the output independent of the R blocks' weights."""
    m = small("FXFRFX")
    x, t, c = inputs(T=6, B=1)
    x2, t2, c2 = x.repeat(2, 1, 1, 1, 1), t.repeat(2, 1), c.repeat(2, 1, 1)
    with torch.no_grad():
        for cut in ("x_swap", "r_swap"):
            d = (traced_forward(m, x2, t2, c2, (cut,)) - traced_forward(m, x2, t2, c2)).abs().max()
            assert d < 1e-5, cut
        xb, tb, cb = inputs(T=6, B=2)
        for cut in ("x_swap", "r_swap"):
            y, y0 = traced_forward(m, xb, tb, cb, (cut,)), traced_forward(m, xb, tb, cb)
            assert (y - y0)[:, 0].abs().max() < 1e-5 and (y - y0)[:, 1:].abs().max() > 1e-4, cut
        y = traced_forward(m, xb, tb, cb, ("r_skip",))
        for p in m.blocks[3].parameters():
            p.add_(0.1)
        assert (traced_forward(m, xb, tb, cb, ("r_skip",)) - y).abs().max() < 1e-6
