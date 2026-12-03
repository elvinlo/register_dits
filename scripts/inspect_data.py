"""Look at a few prepared trajectories: per-step motion statistics (to choose frame skip) and an upscaled video.

  python scripts/inspect_data.py $DATA/prepared/eval --n 5 --out inspect/
Prints, per step: mean absolute pixel change between consecutive frames, agent translation (maze cells) and
rotation (degrees); and the same for frame skip 2. Writes inspect/<name>.mp4 at 4x size with the frame index.
"""
import argparse
from pathlib import Path

import numpy as np


def motion_stats(frames: np.ndarray, pos: np.ndarray, direction: np.ndarray, skip: int) -> dict:
    f = frames[::skip].astype(np.float32)
    p, d = pos[::skip], direction[::skip]
    pix = np.abs(f[1:] - f[:-1]).mean((1, 2, 3))
    trans = np.linalg.norm(p[1:] - p[:-1], axis=-1)
    ang = np.degrees(np.abs(np.arctan2(d[1:, 0] * d[:-1, 1] - d[1:, 1] * d[:-1, 0],
                                       (d[1:] * d[:-1]).sum(-1))))
    q = lambda a: np.percentile(a, [50, 90, 99]).round(3).tolist()
    return dict(pixel_change=q(pix), translation=q(trans), rotation_deg=q(ang),
                still_frac=float((pix < 1.0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="inspect")
    ap.add_argument("--frames", type=int, default=300, help="frames per video")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = np.load(root / "meta.npz")
    for i, name in enumerate(m["names"][: a.n]):
        frames = np.load(root / "frames" / f"{name}.npy")
        for skip in (1, 2):
            s = motion_stats(frames, m["agent_pos"][i], m["agent_dir"][i], skip)
            print(f"{name} skip={skip}  (p50, p90, p99)  " + "  ".join(f"{k}={v}" for k, v in s.items()))
        try:
            import imageio.v2 as iio
            big = frames[: a.frames].repeat(4, 1).repeat(4, 2)
            iio.mimwrite(out / f"{name}.mp4", list(big), fps=8, codec="libx264", quality=8, macro_block_size=1)
        except Exception as e:  # pragma: no cover
            print("video skipped:", e)
    print(f"videos in {out}/")


if __name__ == "__main__":
    main()
