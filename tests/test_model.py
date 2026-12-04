import torch

from regdit.model import DiTConfig, VideoDiT, frame_window_mask


def small(pattern, **kw):
    torch.manual_seed(0)
    cfg = DiTConfig(img=32, patch=8, dim=64, heads=2, registers=4, window=3, pattern=pattern, **kw)
    m = VideoDiT(cfg).eval()
    for p in m.parameters():                       # undo zero-inits so every path carries signal
        if p.dim() > 0 and torch.count_nonzero(p) == 0:
            torch.nn.init.normal_(p, std=0.05)
    return m


def run(m, x, t, c):
    with torch.no_grad():
        return m(x, t, c)


def inputs(T=8, B=1):
    g = torch.Generator().manual_seed(1)
    return (torch.randn(B, T, 3, 32, 32, generator=g), torch.rand(B, T, generator=g),
            torch.randn(B, T, 4, generator=g))


def test_mask():
    m = frame_window_mask(torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]), 2)
    assert m[3, 0] and not m[1, 2] and not m[6, 3] and m[6, 4] and m[6, 7]


def test_causal_all_layer_types():
    for pat in ("FXFX", "FXFR", "FRFR"):
        m = small(pat)
        x, t, c = inputs()
        y0 = run(m, x, t, c)
        x2, t2, c2 = x.clone(), t.clone(), c.clone()
        x2[:, 5:] += 1.0
        t2[:, 5:] = 0.3
        c2[:, 5:] += 1.0
        y1 = run(m, x2, t2, c2)
        assert torch.allclose(y0[:, :5], y1[:, :5], atol=1e-5), pat     # past never sees the future
        assert not torch.allclose(y0[:, 5:], y1[:, 5:]), pat


def test_single_layer_window():
    """One X layer with window 3: frame 5 depends on frames 3..5 only."""
    m = small("X")
    x, t, c = inputs()
    y0 = run(m, x, t, c)
    x2 = x.clone()
    x2[:, 2] += 1.0
    assert torch.allclose(run(m, x2, t, c)[:, 5], y0[:, 5], atol=1e-5)
    x2 = x.clone()
    x2[:, 3] += 1.0
    assert not torch.allclose(run(m, x2, t, c)[:, 5], y0[:, 5])


def test_register_memory_reaches_beyond_window():
    """F R F: frame 6 can depend on frame 0 only through registers with register_memory='all'."""
    x, t, c = inputs()
    x2 = x.clone()
    x2[:, 0] += 1.0
    win = small("FRF", register_memory="window")
    assert torch.allclose(run(win, x2, t, c)[:, 6], run(win, x, t, c)[:, 6], atol=1e-5)
    allm = small("FRF", register_memory="all")
    assert not torch.allclose(run(allm, x2, t, c)[:, 6], run(allm, x, t, c)[:, 6])


def test_register_memory_numeric_window():
    """F R F with register_memory=5 (window 3): frame 6 depends on frames 2..6 through registers, not on frame 1."""
    x, t, c = inputs()
    for mem in (5, "5"):
        m = small("FRF", register_memory=mem)
        y0 = run(m, x, t, c)
        x2 = x.clone()
        x2[:, 1] += 1.0
        assert torch.allclose(run(m, x2, t, c)[:, 6], y0[:, 6], atol=1e-5), mem
        x2 = x.clone()
        x2[:, 2] += 1.0
        assert not torch.allclose(run(m, x2, t, c)[:, 6], y0[:, 6]), mem
    from regdit.flops import flops_per_frame
    cfg = lambda mem: DiTConfig(pattern="FRFR", register_memory=mem)
    assert flops_per_frame(cfg("window"), 30) < flops_per_frame(cfg(16), 30) < flops_per_frame(cfg("all"), 30)
    assert flops_per_frame(cfg(16), 5) == flops_per_frame(cfg("all"), 5)


def test_patches_skip_register_layers():
    """With only R layers between input and output, patch outputs are unaffected by other frames."""
    m = small("R")
    x, t, c = inputs()
    x2 = x.clone()
    x2[:, 0] += 1.0
    assert torch.allclose(run(m, x2, t, c)[:, 4], run(m, x, t, c)[:, 4], atol=1e-5)


def test_stage_params_match():
    a = VideoDiT(DiTConfig(pattern="FXFXFXFXFXFX"))
    b = VideoDiT(DiTConfig(pattern="FXFRFXFXFRFX"))
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())


def test_windowed_attention_matches_masked():
    """The per-window computation of X layers equals the full masked attention."""
    for T in (2, 5, 9):
        a = small("FXFRX")
        b = small("FXFRX", x_attention="mask")
        b.load_state_dict(a.state_dict())
        x, t, c = inputs(T=T, B=2)
        assert torch.allclose(run(a, x, t, c), run(b, x, t, c), atol=1e-5), T
