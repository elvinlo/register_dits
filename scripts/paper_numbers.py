"""Numbers and the Q1 figure for the paper, computed from the per-clip evaluation files in results/.

  python scripts/paper_numbers.py --out results/figures/paper_q1

Prints paired differences (mean ± SEM over the 64 eval clips) of each model against stage 1 seed 0, at 70k and at
140k (decayed checkpoints, raw weights), for teacher-forced and rollout PSNR, and draws absolute teacher-forced
PSNR against GFLOPs per frame at both steps. The shaded band spans the two stage 1 seeds at 70k.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

R = Path("results")
# name, folder, GFLOPs per frame, register-only layers of 9
MODELS = [
    ("Stage 1 s0", "stage1_long", 5.25, 0),
    ("Stage 1 s1", "stage1_long_seed1", 5.25, 0),
    ("No registers", "stage1_noreg_long", 4.61, 0),
    ("r2", "stage2_r2_long", 4.67, 2),
    ("r4", "stage2_r4_long", 4.09, 4),
    ("r6", "stage2_r6_long", 3.51, 6),
    ("r8", "stage2_r8_long", 2.94, 8),
    ("r9", "stage2_r9_long", 2.65, 9),
]


def load(folder, step):
    f = R / folder / "lr_0.0003" / "eval" / f"step{step:07d}_raw_perclip.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k].mean(1) for k in ("tf_psnr", "psnr", "lpips")}  # per clip, mean over the 24 frames


def paired(a, b):
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/paper_q1")
    a = ap.parse_args()
    table = {}
    for step in (70000, 140000):
        ref = load("stage1_long", step)
        print(f"\n== {step // 1000}k, raw, other - stage 1 seed 0 (mean ± SEM over clips)")
        print(f"{'model':14s} {'TF PSNR':>8s} {'rollout':>8s} {'d TF':>15s} {'d rollout':>15s}")
        for name, folder, gf, nr in MODELS:
            m = load(folder, step)
            if m is None:
                continue
            dtf, dro = paired(m["tf_psnr"], ref["tf_psnr"]), paired(m["psnr"], ref["psnr"])
            table.setdefault(step, {})[name] = dict(gflops=gf, n_r=nr, tf=float(m["tf_psnr"].mean()),
                                                    rollout=float(m["psnr"].mean()), d_tf=dtf, d_rollout=dro)
            print(f"{name:14s} {m['tf_psnr'].mean():8.2f} {m['psnr'].mean():8.2f} "
                  f"{dtf[0]:+7.2f} ± {dtf[1]:.2f} {dro[0]:+7.2f} ± {dro[1]:.2f}")
    # r9 vs r6 and r4 at 140k, and r9 at 240k vs its 140k
    r9c = np.load(R / "stage2_r9_conv/lr_0.0003/eval/step0240000_raw_perclip.npz")
    r9 = load("stage2_r9_long", 140000)
    print("\nr9 240k - r9 140k (raw): TF %+.2f ± %.2f, rollout %+.2f ± %.2f" % (
        *paired(r9c["tf_psnr"].mean(1), r9["tf_psnr"]), *paired(r9c["psnr"].mean(1), r9["psnr"])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps({str(k): v for k, v in table.items()}, indent=1))
    plot(table, a.out)


def plot(table, out):
    """Absolute teacher-forced PSNR against FLOPs per frame, at 70k and 140k. The band spans the two stage 1 seeds
    at 70k. Standard errors over clips (<= 0.08 dB) are smaller than the markers and are not drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "pdf.fonttype": 42})
    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    colors = {70000: "#257de0", 140000: "#f47230"}  # categorical slots 1 and 2 of the reference palette
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    lo, hi = table[70000]["Stage 1 s0"]["tf"], table[70000]["Stage 1 s1"]["tf"]
    ax.axhspan(lo, hi, color="#d9d9d9", alpha=0.6, lw=0, zorder=0)
    ax.text(2.85, lo + 0.04, "range of two stage 1 seeds", color=ink2, fontsize=6, va="bottom", ha="left")
    label = {"No registers": "no reg.", "Stage 1 s0": "stage 1", "Stage 1 s1": "stage 1, seed 1"}
    seed0 = {70000: "stage 1, seed 0", 140000: "stage 1"}
    pos = {70000: {"r4": (0, -0.2), "No registers": (-0.07, 0, "right"), "r2": (0.07, -0.05, "left"),
                   "Stage 1 s0": (0.08, 0, "left"), "Stage 1 s1": (0.08, 0, "left")},
           140000: {"r4": (0, -0.2), "Stage 1 s0": (0, 0.12)}}
    for step, rows in table.items():
        names = list(rows)
        xs = [rows[n]["gflops"] for n in names]
        ys = [rows[n]["tf"] for n in names]
        ax.plot(xs, ys, "o", ms=4, color=colors[step], mec="white", mew=0.6, zorder=3, label=f"{step // 1000}k steps")
        for x, y, n in zip(xs, ys, names):
            txt = seed0[step] if n == "Stage 1 s0" else label.get(n, n)
            if not txt:
                continue
            dx, dy, *ha = pos[step].get(n, (0, 0.12))
            ha = ha[0] if ha else "center"
            ax.text(x + dx, y + dy, txt, ha=ha, va="center" if dy == 0 else "bottom" if dy > 0 else "top",
                    fontsize=6, color=ink)
    ax.set_xlabel("GFLOPs per frame")
    ax.set_ylabel("Teacher-forced PSNR (dB)")
    ax.set_xlim(2.3, 6.25)
    ax.set_ylim(32.2, 36.1)
    ax.grid(axis="y", color=grid, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=6, handletextpad=0.2)
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {out}.pdf/png")


if __name__ == "__main__":
    main()
