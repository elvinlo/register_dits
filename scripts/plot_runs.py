"""Overlay training and evaluation curves of the Q1 runs (stage 1 seeds, stage 1 without registers, r2 ... r9).

  python scripts/plot_runs.py --root results --out results/figures/q1 [--max-step 70000]
Reads <root>/<exp>/lr_0.0003/{log.jsonl, eval/step*.json, eval/step*_testloss.json, eval/step*_perclip.npz} and writes
  <out>_curves.png/.pdf   training loss, validation loss (EMA), test loss, teacher-forced PSNR, rollout PSNR and LPIPS
  <out>_vs_stage1.png/.pdf  the same runs relative to stage 1 seed 0: validation-loss ratio and paired per-clip PSNR
                            differences (mean ± SEM over the 64 eval clips) at every full evaluation
The dotted line at 50k marks the start of the linear learning-rate decay to 0 at 70k. Evaluations use EMA weights;
hollow markers at 70k are the raw weights, which beat the EMA after the decay. Runs still training are drawn as far
as they have got.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed order and colours (categorical palette validated for adjacent pairs; the order never changes between plots).
RUNS = [("stage1_long", "Stage 1, seed 0", "#257de0"), ("stage1_long_seed1", "Stage 1, seed 1", "#f47230"),
        ("stage1_noreg_long", "Stage 1, no registers", "#00b894"), ("stage2_r2_long", "r2", "#f2a600"),
        ("stage2_r4_long", "r4", "#ee7fac"), ("stage2_r6_long", "r6", "#008a17"),
        ("stage2_r8_long", "r8", "#6a4ce2"), ("stage2_r9_long", "r9", "#ec4647")]
REF = "stage1_long"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


MAX_STEP = 70000            # --max-step: last step drawn (logs of runs continuing past it are cut there)


def load(root: Path, exp: str):
    d = root / exp / "lr_0.0003"
    if not (d / "log.jsonl").exists():
        return None
    rows = [r for r in (json.loads(l) for l in open(d / "log.jsonl")) if r["step"] <= MAX_STEP]
    r = dict(train=[(x["step"], x["loss_smooth"]) for x in rows if "loss_smooth" in x and x["step"] >= 500],
             val=[(x["step"], x["val_ema_loss"], x["val_loss"]) for x in rows if "val_loss" in x], ev={}, raw={})
    for f in sorted((d / "eval").glob("step???????.json")):
        s = int(f.stem[4:])
        if s > MAX_STEP:
            continue
        tl = d / "eval" / f"step{s:07d}_testloss.json"
        e = json.load(open(f))
        if "tf_psnr_mean" in e and tl.exists():
            t = json.load(open(tl))
            r["ev"][s] = dict(e, test_ema=t["ema_loss"], test_raw=t["raw_loss"], pc=np.load(d / "eval" / f"{f.stem}_perclip.npz"))
            fr = d / "eval" / f"{f.stem}_raw.json"
            if fr.exists():
                r["raw"][s] = dict(json.load(open(fr)), test_raw=t["raw_loss"],
                                   pc=np.load(d / "eval" / f"{f.stem}_raw_perclip.npz"))
    return r


def style(ax, title, ylabel=None, log=False):
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1.5, 2, 3, 4, 6, 10, 15]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.axvline(50000, color="#999999", lw=0.8, ls=":", zorder=0)
    ax.set_xlim(0, MAX_STEP * 1.03)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))


def line(ax, xs, ys, col, marker=False, z=2):
    kw = dict(marker="o", ms=4, mec="white", mew=1.0) if marker else {}
    ax.plot(xs, ys, color=col, lw=1.6, solid_capstyle="round", zorder=z, **kw)


def raw_point(ax, x, y, col):
    ax.plot([x], [y], marker="o", ms=5, mfc="white", mec=col, mew=1.5, ls="none", zorder=5)


def curves(data, out: Path):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.6))
    a = axs.ravel()
    for exp, lab, col in RUNS:
        r = data.get(exp)
        if r is None:
            continue
        z = 3 if exp == REF else 2           # the reference stays visible on top
        if r["train"]:
            s, v = zip(*r["train"])
            line(a[0], s, np.array(v) * 1e4, col, z=z)
        if r["val"]:
            s, e, _ = zip(*r["val"])
            line(a[1], s, np.array(e) * 1e4, col, z=z)
        ev = sorted(r["ev"])
        if ev:
            line(a[2], ev, [r["ev"][s]["test_ema"] * 1e4 for s in ev], col, True, z)
            line(a[3], ev, [r["ev"][s]["tf_psnr_mean"] for s in ev], col, True, z)
            line(a[4], ev, [r["ev"][s]["psnr_mean"] for s in ev], col, True, z)
            line(a[5], ev, [r["ev"][s]["lpips_mean"] for s in ev], col, True, z)
        for s, w in r["raw"].items():
            raw_point(a[2], s, w["test_raw"] * 1e4, col)
            raw_point(a[3], s, w["tf_psnr_mean"], col)
            raw_point(a[4], s, w["psnr_mean"], col)
            raw_point(a[5], s, w["lpips_mean"], col)
    style(a[0], "(a) Training loss (smoothed)", "loss (×10⁻⁴)", log=True)
    style(a[1], "(b) Validation loss, EMA weights (64 clips, every 2k)", "loss (×10⁻⁴)", log=True)
    style(a[2], "(c) Test loss, EMA weights (256 held-out clips)", "loss (×10⁻⁴)", log=True)
    style(a[3], "(d) Teacher-forced PSNR (64 clips × 24 frames)", "dB")
    style(a[4], "(e) Rollout PSNR (8 context → 24 frames)", "dB")
    style(a[5], "(f) Rollout LPIPS (lower is better)", "LPIPS")
    for ax, base, txt in ((a[3], 21.54, "copy previous true frame 21.54"), (a[4], 17.27, "copy last context frame 17.27"),
                          (a[5], 0.300, "copy last context frame 0.300")):
        ax.axhline(base, color="#999999", lw=0.8, ls="--", zorder=0)
        ax.text(MAX_STEP * 1.015, base, txt, fontsize=7, color=INK2, va="bottom", ha="right")
    for ax in axs[1]:
        ax.set_xlabel("training step", color=INK2)
    a[0].set_ylim(1.5, 15)
    a[1].set_ylim(1.5, 15)
    a[2].set_ylim(1.5, 6)
    handles = [matplotlib.lines.Line2D([], [], color=c, lw=2, label=l) for e, l, c in RUNS if e in data]
    handles += [matplotlib.lines.Line2D([], [], marker="o", ms=5, mfc="white", mec=INK2, ls="none", label="70k, raw weights"),
                matplotlib.lines.Line2D([], [], color="#999999", ls=":", label="lr decay starts (50k)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}_curves.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def vs_ref(data, out: Path):
    ref = data[REF]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    vref = {s: e for s, e, _ in ref["val"]}
    offsets = np.linspace(-700, 700, len(RUNS) - 1)
    k = 0
    for exp, lab, col in RUNS:
        r = data.get(exp)
        if r is None or exp == REF:
            continue
        pts = [(s, 100 * (e / vref[s] - 1)) for s, e, _ in r["val"] if s in vref and s >= 4000]
        if pts:
            line(axs[0], *zip(*pts), col)
        for i, key in ((1, "tf_psnr"), (2, "psnr")):
            xs, ms, es = [], [], []
            for s in sorted(r["ev"]):
                if s in ref["ev"]:
                    dlt = r["ev"][s]["pc"][key].mean(1) - ref["ev"][s]["pc"][key].mean(1)
                    xs.append(s + offsets[k]); ms.append(dlt.mean()); es.append(dlt.std(ddof=1) / np.sqrt(len(dlt)))
            if xs:
                axs[i].errorbar(xs, ms, yerr=es, color=col, lw=1.6, marker="o", ms=4, mec="white", mew=1.0, capsize=0,
                                elinewidth=1.0)
        k += 1
    style(axs[0], "(a) Validation loss (EMA) vs stage 1 seed 0", "% difference")
    style(axs[1], "(b) Teacher-forced PSNR, paired vs stage 1 seed 0", "dB (mean ± SEM, 64 clips)")
    style(axs[2], "(c) Rollout PSNR, paired vs stage 1 seed 0", "dB (mean ± SEM, 64 clips)")
    for ax in axs:
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("training step", color=INK2)
    axs[0].set_ylim(-15, 15)
    handles = [matplotlib.lines.Line2D([], [], color=c, lw=2, label=l) for e, l, c in RUNS if e in data and e != REF]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}_vs_stage1.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="results/figures/q1")
    ap.add_argument("--max-step", type=int, default=70000)
    a = ap.parse_args()
    global MAX_STEP
    MAX_STEP = a.max_step
    data = {e: r for e, _, _ in RUNS if (r := load(Path(a.root), e)) is not None}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    curves(data, Path(a.out))
    if REF in data:
        vs_ref(data, Path(a.out))
    for e, r in data.items():
        print(f"{e:20s} last logged step {max(s for s, *_ in r['val']) if r['val'] else 0:6d}  full evals {sorted(r['ev'])}"
              f"  raw {sorted(r['raw'])}")


if __name__ == "__main__":
    main()
