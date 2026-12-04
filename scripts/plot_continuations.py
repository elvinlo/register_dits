"""Training and validation curves of the runs continued past 70k (re-warmed learning rate, 70k -> 140k).

  python scripts/plot_continuations.py --root <dir> --out results/figures/continuations
Reads <root>/<exp>/lr_0.0003/log.jsonl for stage 1 seed 0, r4, r6 and r9 (runs still training are drawn as far as
they have got) and writes <out>.png/.pdf with four panels against training step: smoothed training loss, validation
loss with raw weights, validation loss with EMA weights (both on the same 64 held-out clips, every 2k steps), and the
learning rate. Shaded: the two linear decays to 0 (50k -> 70k, 120k -> 140k).
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_runs import GRID, INK, INK2, RUNS  # noqa: E402  (same colours as the Q1 figures)

EXPS = ["stage1_long", "stage2_r4_long", "stage2_r6_long", "stage2_r9_long"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="results/figures/continuations")
    a = ap.parse_args()
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    ax = axs.ravel()
    handles = []
    for exp, lab, col in RUNS:
        f = Path(a.root) / exp / "lr_0.0003" / "log.jsonl"
        if exp not in EXPS or not f.exists():
            continue
        rows = [json.loads(l) for l in open(f)]
        tr = [(r["step"], r["loss_smooth"]) for r in rows if "loss_smooth" in r and r["step"] >= 2000]
        va = [(r["step"], r["val_loss"], r["val_ema_loss"]) for r in rows if "val_loss" in r and r["step"] >= 2000]
        lr = [(r["step"], r["lr"]) for r in rows if "loss" in r]
        last = max(s for s, *_ in tr)
        kw = dict(color=col, lw=1.5, solid_capstyle="round")
        ax[0].plot(*zip(*[(s, v * 1e4) for s, v in tr]), **kw)
        ax[1].plot([s for s, *_ in va], [r * 1e4 for _, r, _ in va], **kw)
        ax[2].plot([s for s, *_ in va], [e * 1e4 for *_, e in va], **kw)
        ax[3].plot(*zip(*[(s, v * 1e4) for s, v in lr]), **kw)
        handles.append(matplotlib.lines.Line2D([], [], color=col, lw=2, label=f"{lab} (at {last / 1000:.0f}k)"))
    titles = ["(a) Training loss (smoothed)", "(b) Validation loss, raw weights (64 clips, every 2k)",
              "(c) Validation loss, EMA weights (same clips)", "(d) Learning rate"]
    for i, (x, t) in enumerate(zip(ax, titles)):
        x.set_title(t, loc="left", fontsize=9, color=INK)
        for lo, hi in ((50000, 70000), (120000, 140000)):
            x.axvspan(lo, hi, color="#f2f2f2", zorder=0, lw=0)
        x.axvline(70000, color="#999999", lw=0.8, ls=":", zorder=0)
        x.grid(True, color=GRID, lw=0.6)
        x.set_axisbelow(True)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            x.spines[s].set_color("#bbbbbb")
        x.tick_params(colors=INK2, labelsize=8)
        x.set_xlim(0, 142000)
        x.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20000))
        x.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        if i < 3:
            x.set_yscale("log")
            x.set_ylim(1.1, 4.0)
            x.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1.2, 1.5, 2, 2.5, 3, 4]))
            x.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            x.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            x.set_ylabel("loss (×10⁻⁴)", color=INK2)
        else:
            x.set_ylabel("lr (×10⁻⁴)", color=INK2)
            x.set_ylim(0, 3.3)
    for x in axs[1]:
        x.set_xlabel("training step", color=INK2)
    handles.append(matplotlib.patches.Patch(color="#f2f2f2", label="linear lr decay to 0"))
    handles.append(matplotlib.lines.Line2D([], [], color="#999999", ls=":", label="70k: re-warm starts"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=160, bbox_inches="tight")
    print(f"wrote {a.out}.png")


if __name__ == "__main__":
    main()
