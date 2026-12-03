"""Frame-level metrics against ground truth. Inputs (..., 3, H, W) in [-1, 1]; outputs one value per frame."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    mse = ((pred - gt) / 2).pow(2).flatten(-3).mean(-1)                   # images rescaled to [0, 1]
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gauss(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None]).expand(3, 1, size, size)


def ssim(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Standard SSIM (11x11 Gaussian window, per channel, averaged), on [0, 1] images."""
    shape = pred.shape[:-3]
    x = ((pred + 1) / 2).reshape(-1, *pred.shape[-3:]).float()
    y = ((gt + 1) / 2).reshape(-1, *gt.shape[-3:]).float()
    w = _gauss(device=x.device)
    f = lambda z: F.conv2d(z, w, groups=3)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1).reshape(shape)


class LPIPS:
    """Wrapper around the `lpips` package (AlexNet); None if the package is unavailable."""

    def __init__(self, device):
        try:
            import lpips
            self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        except Exception as e:  # pragma: no cover
            print("[metrics] LPIPS unavailable:", repr(e))
            self.net = None

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, gt: torch.Tensor):
        if self.net is None:
            return None
        shape = pred.shape[:-3]
        d = self.net(pred.reshape(-1, *pred.shape[-3:]).float(), gt.reshape(-1, *gt.shape[-3:]).float())
        return d.flatten().reshape(shape)
