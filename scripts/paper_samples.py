"""Sample figures for the paper's appendix, assembled from the evaluation sample files (no new generation).

  python scripts/paper_samples.py

Each evaluation saved `<step>_raw_samples.png` (first 4 of the 64 eval clips; per clip, rows: ground truth, rollout,
teacher-forced; 24 generated frames of 64x64) and `<step>_raw_samples.mp4` (8 clips, 8 context + 24 frames, the
same rows, upscaled 3x, lossy; not every evaluation kept one). Clips and noise seeds are identical across models, so rows are directly comparable.
Each figure row is: the last context frame (from the MP4, downsampled), then every other generated frame.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

R = Path("results")
OUT = R / "figures"
S = 64
FRAMES = list(range(0, 24, 2))  # generated frames 1, 3, ..., 23 (0-based indices)


def load(folder, step, tag="raw"):
    stem = R / folder / "lr_0.0003" / "eval" / f"step{step:07d}_{tag}_samples"
    png = np.asarray(Image.open(f"{stem}.png").convert("RGB"))
    ctx = None
    if Path(f"{stem}.mp4").exists():
        import imageio.v2 as iio
        ctx = iio.get_reader(f"{stem}.mp4").get_data(7)  # last context frame, all clips, 3x upscaled
    return png, ctx


def row(png, clip, kind):  # kind 0 = ground truth, 1 = rollout, 2 = teacher-forced
    r = png[(clip * 3 + kind) * S:(clip * 3 + kind + 1) * S]
    return [r[:, f * S:(f + 1) * S] for f in FRAMES]


def context(ctx, clip):
    tile = ctx[0:3 * S, clip * 3 * S:(clip + 1) * 3 * S]  # top row of the stacked MP4 tile = context frame
    return np.asarray(Image.fromarray(tile).resize((S, S), Image.BOX))


def figure(models, clips, out, title_rows=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {name: load(*src) for name, src, _ in models}
    ref_png = data[models[0][0]][0]
    ref_ctx = next(c for _, c in data.values() if c is not None)  # context frames are real data, same for all
    for name, (png, _) in data.items():  # same clips for every model
        for c in clips:
            assert np.array_equal(row(png, c, 0)[0], row(ref_png, c, 0)[0]), name
    rows, labels = [], []
    for c in clips:
        rows.append([context(ref_ctx, c)] + row(ref_png, c, 0)); labels.append(f"clip {c + 1}: ground truth")
        for name, _, kind in models:
            png, ctx = data[name]
            rows.append([context(ref_ctx, c)] + row(png, c, kind)); labels.append(name)
    gap = 3
    W = len(rows[0]) * S + (len(rows[0]) - 1) + 6
    canvas = np.full((len(rows) * (S + 1) + (len(clips) - 1) * 10, W, 3), 255, np.uint8)
    y, ys = 0, []
    for i, r in enumerate(rows):
        if i and i % (len(models) + 1) == 0:
            y += 10
        x = 0
        for j, t in enumerate(r):
            canvas[y:y + S, x:x + S] = t
            x += S + (6 if j == 0 else 1)
        ys.append(y + S / 2)
        y += S + 1
    h, w = canvas.shape[:2]
    lab_w = 150
    fig = plt.figure(figsize=((w + lab_w) / 150, (h + 18) / 150), dpi=150)
    ax = fig.add_axes([lab_w / (w + lab_w), 0, w / (w + lab_w), h / (h + 18)])
    ax.imshow(canvas, interpolation="nearest")
    ax.set_axis_off()
    for yy, lab in zip(ys, labels):
        ax.text(-8, yy, lab, ha="right", va="center", fontsize=5.5,
                fontweight="bold" if "ground truth" in lab else "normal")
    xs = [S / 2] + [S + 6 + k * (S + 1) + S / 2 for k in range(len(FRAMES))]
    heads = ["context 8"] + [str(f + 1) for f in FRAMES]
    for xx, hd in zip(xs, heads):
        ax.text(xx, -6, hd, ha="center", va="bottom", fontsize=5.5, color="#444444")
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", out)


def main():
    m140 = [("stage 1, 140k", ("stage1_long", 140000), 1), ("r4, 140k", ("stage2_r4_long", 140000), 1),
            ("r6, 140k", ("stage2_r6_long", 140000), 1), ("r9, 140k", ("stage2_r9_long", 140000), 1),
            ("r9, 240k", ("stage2_r9_conv", 240000), 1),
            ("r9, 140k, teacher-forced", ("stage2_r9_long", 140000), 2)]
    figure(m140, [0, 1], OUT / "samples_140k_a")
    figure(m140, [2, 3], OUT / "samples_140k_b")
    m70 = [(n, (f, 70000), 1) for n, f in [("stage 1 s0, 70k", "stage1_long"), ("stage 1 s1, 70k", "stage1_long_seed1"),
                                           ("no registers, 70k", "stage1_noreg_long"), ("r2, 70k", "stage2_r2_long"),
                                           ("r4, 70k", "stage2_r4_long"), ("r6, 70k", "stage2_r6_long"),
                                           ("r8, 70k", "stage2_r8_long"), ("r9, 70k", "stage2_r9_long")]]
    figure(m70, [2], OUT / "samples_70k_clip3")


if __name__ == "__main__":
    main()
