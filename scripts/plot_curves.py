"""Paper-style loss-curve figure from one or more runs' log.jsonl.

  python scripts/plot_curves.py RUN_DIR [RUN_DIR ...] --labels "lr 1e-4" "lr 2e-4" --out fig_lr_sweep
Writes <out>.pdf and <out>.png: (a) training loss (mean per logging window) and (b) held-out validation loss for
the raw weights (solid) and the EMA weights (dashed), both against training step on log-scaled y axes.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run: Path):
    rows = [json.loads(l) for l in open(run / "log.jsonl")]
    train = [(r["step"], r["loss"]) for r in rows if "loss" in r and "val_loss" not in r and r["step"] > 1]
    val = [(r["step"], r["val_loss"], r["val_ema_loss"]) for r in rows if "val_loss" in r]
    return train, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", default="loss_curves")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    labels = a.labels or [Path(r).name for r in a.runs]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    colors = plt.cm.viridis([0.1 + 0.8 * i / max(len(a.runs) - 1, 1) for i in range(len(a.runs))])
    for run, lab, col in zip(a.runs, labels, colors):
        train, val = load(Path(run))
        if train:
            ax[0].plot(*zip(*train), color=col, lw=1.2, label=lab)
        if val:
            s, v, e = zip(*val)
            ax[1].plot(s, v, color=col, lw=1.2, marker="o", ms=2.5, label=f"{lab}")
            ax[1].plot(s, e, color=col, lw=1.0, ls="--", alpha=0.8)
    ax[0].set_title("(a) training loss", fontsize=9)
    ax[1].set_title("(b) validation loss (solid: raw, dashed: EMA)", fontsize=9)
    for x in ax:
        x.set_yscale("log")
        x.set_xlabel("training step")
        x.grid(alpha=0.25, lw=0.5)
    ax[0].set_ylabel("loss")
    ax[1].legend(frameon=False, fontsize=8)
    if a.title:
        fig.suptitle(a.title, fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {a.out}.pdf/.png")


if __name__ == "__main__":
    main()
