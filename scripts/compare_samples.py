"""Side-by-side rollout sheets from several runs' sample PNGs of the SAME evaluation clips.

  python scripts/compare_samples.py --out cmp/step20000 a.png:"S1 seed0" b.png:r2 c.png:r4

Each input is an evaluate.py `*_samples.png` (per clip: ground truth, rollout, teacher-forced rows of 64-px frames).
Writes <out>_part{0,1}.png: for each clip, the ground truth on top, then every run's rollout (and with --tf, also its
teacher-forced row), labelled and upscaled 2x. Ground truth is taken from the first input.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="path.png:label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tf", action="store_true", help="also show teacher-forced rows")
    ap.add_argument("--px", type=int, default=64)
    a = ap.parse_args()
    runs = [(p.rsplit(":", 1)[0], p.rsplit(":", 1)[1]) for p in a.inputs]
    ims = [(np.array(Image.open(p).convert("RGB")), lab) for p, lab in runs]
    px = a.px
    n_clips = ims[0][0].shape[0] // (3 * px)
    row = lambda im, c, k: im[(c * 3 + k) * px:(c * 3 + k + 1) * px]
    for part, clips in enumerate([range(0, min(2, n_clips)), range(2, n_clips)]):
        rows, labels = [], []
        for c in clips:
            rows.append(row(ims[0][0], c, 0)); labels.append(f"clip {c}: ground truth")
            for im, lab in ims:
                rows.append(row(im, c, 1)); labels.append(f"{lab} rollout")
                if a.tf:
                    rows.append(row(im, c, 2)); labels.append(f"{lab} teacher-forced")
        if not rows:
            continue
        img = np.concatenate(rows, 0)
        img = np.concatenate([np.full((img.shape[0], 150, 3), 255, np.uint8), img], 1)
        pil = Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST)
        d = ImageDraw.Draw(pil)
        for i, lab in enumerate(labels):
            d.text((6, i * 2 * px + px - 8), lab, fill=(0, 0, 0))
        pil.save(f"{a.out}_part{part}.png")
        print(f"{a.out}_part{part}.png {pil.size}")


if __name__ == "__main__":
    main()
