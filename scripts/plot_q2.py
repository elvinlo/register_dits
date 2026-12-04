"""Q2 figure: does seeing all earlier registers help on revisits? From scripts/memory_eval.py outputs.

  python scripts/plot_q2.py --root <dir with <base>_{<arm>,window,base}_raw.npz> --base stage2_r9_long [--arm all] --out <out>
Writes <out>.png/.pdf with two rows:
  top: v-MSE of the --arm arm ("all", or a register window such as "16") relative to the "window" arm, by gap since the last separate visit of the view, for
       target frames t >= --t-min (on-distribution for both arms; see results/q2_register_memory/README.md), one panel
       per noise level. The base model (no fine-tuning) relative to "window" is drawn for reference. Error bars: SEM
       over clips of the per-clip mean of log(ratio).
  bottom: the same ratio against the target frame's position in the clip (all evaluated frames; with every target
       evaluated it shows why early targets are excluded). Symlog y axis only when some ratio exceeds 20%.
Prints the per-bucket numbers.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"
COL = {"arm": "#c2410c", "base": "#64748b"}
BUCKETS = [("first", lambda g: g == -1), ("1-8", lambda g: (g >= 1) & (g <= 8)), ("9-32", lambda g: (g >= 9) & (g <= 32)),
           ("33-63", lambda g: (g >= 33) & (g <= 63)), ("64+", lambda g: g >= 64)]


def per_clip_ratio(a, b, m):
    """Per-clip mean of log(a/b) over the frames in m; clips with no frames are dropped. a, b: (N, T); m: (N, T)."""
    lr = np.where(m, np.log(a / b), np.nan)
    n = m.sum(1)
    return np.nanmean(lr[n > 0], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--base", default="stage2_r9_long")
    ap.add_argument("--t-min", type=int, default=65)
    ap.add_argument("--arm", default="all", help='the arm compared with "window": "all" or a number of frames, e.g. 16')
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Path(a.root)
    D = {k: np.load(R / f"{a.base}_{k}_raw.npz") for k in (a.arm, "window", "base") if (R / f"{a.base}_{k}_raw.npz").exists()}
    if a.arm in D:
        D["arm"] = D.pop(a.arm)
    desc = "all earlier registers" if a.arm == "all" else f"registers of the last {a.arm} frames"
    W = D["window"]
    levels, gap = W["levels"], W["gap"]
    N, T = gap.shape
    t = np.arange(T)[None].repeat(N, 0)
    ok = ~np.isnan(W["vmse"][..., 0])
    for k in D:
        ok &= ~np.isnan(D[k]["vmse"][..., 0])
    fig, axs = plt.subplots(2, len(levels), figsize=(4 * len(levels), 6.6))
    print(f"relative v-MSE vs window, targets t >= {a.t_min} (mean ± SEM over clips)")
    for j, u in enumerate(levels):
        ax = axs[0, j]
        for k, off in (("arm", -0.12), ("base", 0.12)):
            if k not in D:
                continue
            ys, es = [], []
            for name, f in BUCKETS:
                m = ok & f(gap) & (t >= a.t_min)
                r = per_clip_ratio(D[k]["vmse"][..., j], W["vmse"][..., j], m)
                ys.append(100 * (np.exp(r.mean()) - 1))
                es.append(100 * r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else 0)
            x = np.arange(len(BUCKETS)) + off
            ax.errorbar(x, ys, yerr=es, fmt="o", color=COL[k], ms=6, capsize=3, lw=1.5,
                        label={"arm": f"{a.arm} − window (fine-tuned, {desc})", "base": "base − window (no fine-tune)"}[k])
            print(f"  u={u:g} {(a.arm if k == 'arm' else k):6s} " + "  ".join(f"{n} {y:+.1f}±{e:.1f}%" for (n, _), y, e in zip(BUCKETS, ys, es)))
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(range(len(BUCKETS)))
        ax.set_xticklabels([n for n, _ in BUCKETS])
        ax.set_title(f"noise level {u:g}", loc="left", fontsize=9, color=INK)
        if j == 0:
            ax.set_ylabel(f"v-MSE vs window arm (%), t ≥ {a.t_min}", color=INK2)
        ax.set_xlabel("frames since the view was last seen (separate visit)", color=INK2, fontsize=8)
        ax2 = axs[1, j]
        if "arm" in D:
            edges = np.arange(8, T + 1, 8)
            xs, ys, es = [], [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = ok & (t >= lo) & (t < hi)
                if not m.any():                    # evaluated only from --t-min on (memory_eval.py --t-min)
                    continue
                r = per_clip_ratio(D["arm"]["vmse"][..., j], W["vmse"][..., j], m)
                xs.append((lo + hi - 1) / 2)
                ys.append(100 * (np.exp(r.mean()) - 1))
                es.append(100 * r.std(ddof=1) / np.sqrt(len(r)))
            ax2.errorbar(xs, ys, yerr=es, fmt="o-", color=COL["arm"], ms=4, capsize=2, lw=1.5)
        ax2.axvline(a.t_min - 0.5, color="#999999", lw=0.8, ls=":")
        ax2.axhline(0, color="#999999", lw=0.8)
        if "arm" in D and max(abs(y) for y in ys) > 20:
            ax2.set_yscale("symlog", linthresh=20)
        ax2.set_xlim(0, T)
        ax2.set_xlabel("target frame position in the 128-frame clip", color=INK2, fontsize=8)
        if j == 0:
            ax2.set_ylabel(f"{a.arm} vs window v-MSE (%), all frames", color=INK2)
        ax2.text(a.t_min + 1, ax2.get_ylim()[1] * 0.5, f"t ≥ {a.t_min}: clean history as in fine-tuning", fontsize=7, color=INK2)
    for ax in axs.ravel():
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
        ax.tick_params(colors=INK2, labelsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=160, bbox_inches="tight")
    print(f"wrote {a.out}.png")


if __name__ == "__main__":
    main()
