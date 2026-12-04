"""Q2 memory evaluation: per-frame prediction error on long held-out clips, grouped by how long ago the current view
was last seen.

  python scripts/memory_eval.py CKPT --data ~/memory_maze/prepared/eval --out ~/q2/<name> [--raw-weights]
      [--register-memory all|window|N] [--clips 256 --clip-len 128 --levels 0.2 0.5 0.8] [--swap-older K]
  python scripts/memory_eval.py --compare A.npz B.npz [--labels a b]     # paired differences per bucket

For every clip and target frame t >= --t-min, frames 0..t-1 are clean, frame t gets noise level u, and the model
predicts v. Recorded per (clip, t, u): the v-MSE and the PSNR of the implied clean frame x0 = a x_t - s v (how well
the model knows the frame's content at that noise). Frames are grouped by the gap since the agent last saw the same
view in a SEPARATE earlier visit (position within 0.5 maze units, heading within 45 degrees; a continuous stay in the
view does not count): "first" (no earlier visit in the clip), then gaps 1-8, 9-32, 33-63, 64+ frames. With W = 8 and
k register-only layers, the window chains information back at most k * 7 frames (63 for r9), so the 64+ group is
beyond reach unless the R layers see all earlier registers (register_memory="all").
--swap-older K: for target t, the frames at lag >= K (frames 0..t-K) and their poses come from another clip (the next
one in the set), with the same noise draws. Compared with the unswapped run, this measures how much the prediction
depends on history at least K frames back. For r9 with an 8-frame register window and K = 64 it must not change
anything (the chained reach is 63 frames), which checks the masking.
Writes <out>.npz (vmse, psnr, gap, levels) and <out>.json (per-bucket means, SEM over clips).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regdit.data import MemoryMazeClips  # noqa: E402
from regdit.diffusion import alpha_sigma  # noqa: E402
from regdit.model import DiTConfig, VideoDiT  # noqa: E402

BUCKETS = [("first", -1, -1), ("1-8", 1, 8), ("9-32", 9, 32), ("33-63", 33, 63), ("64+", 64, 10 ** 9)]


def revisit_gaps(pos: np.ndarray, d: np.ndarray, dist: float = 0.5, cos_min: float = np.cos(np.pi / 4)) -> np.ndarray:
    """(T, 2) positions, (T, 2) unit headings -> (T,) frames since the last SEPARATE earlier visit of the same view,
    -1 if none."""
    T = len(pos)
    gap = np.full(T, -1)
    for t in range(1, T):
        near = (np.linalg.norm(pos[:t] - pos[t], axis=-1) < dist) & (d[:t] @ d[t] > cos_min)
        a = t
        while a > 0 and near[a - 1]:
            a -= 1                                   # the current continuous stay in this view
        prev = np.nonzero(near[:max(a - 1, 0)])[0]
        if len(prev):
            gap[t] = t - prev[-1]
    return gap


def bucket_of(g: np.ndarray) -> np.ndarray:
    out = np.full(g.shape, -1)
    for i, (_, lo, hi) in enumerate(BUCKETS):
        out[(g >= lo) & (g <= hi)] = i
    return out


def summarize(vmse, psnr, gap, levels, t_min):
    """Per bucket and level: mean over frames, and SEM over clips (each clip's frames averaged first)."""
    b = bucket_of(gap)
    res = {}
    for i, (name, _, _) in enumerate(BUCKETS):
        m = (b == i) & ~np.isnan(vmse[..., 0])
        m[:, :t_min] = False
        clips = m.any(1)
        r = dict(frames=int(m.sum()), clips=int(clips.sum()))
        for j, u in enumerate(levels):
            for key, arr in (("vmse", vmse[..., j]), ("psnr", psnr[..., j])):
                per_clip = np.array([arr[c][m[c]].mean() for c in np.nonzero(clips)[0]])
                r[f"{key}_u{u}"] = float(arr[m].mean()) if m.any() else None
                r[f"{key}_u{u}_sem"] = float(per_clip.std(ddof=1) / np.sqrt(len(per_clip))) if len(per_clip) > 1 else None
        res[name] = r
    return res


@torch.no_grad()
def run(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu")
    mc = dict(ck["config"]["model"])
    if a.register_memory:
        mc["register_memory"] = a.register_memory
    model = VideoDiT(DiTConfig(**mc))
    model.load_state_dict(ck["model" if a.raw_weights else "ema"])
    model.to(dev).eval()
    ms = ck["config"]["data"].get("maze_size", 9.0)
    ds = MemoryMazeClips(a.data, clip_len=a.clip_len, maze_size=ms, fixed=True, limit=a.clips, seed=a.seed)
    xs, cs = zip(*[(it["frames"], it["cond"]) for it in (ds[i] for i in range(len(ds)))])
    X, C = torch.stack(xs), torch.stack(cs)                       # (N, T, 3, 64, 64), (N, T, 4)
    pos = ((C[..., :2].numpy() + 1) / 2) * ms
    gap = np.stack([revisit_gaps(p, d) for p, d in zip(pos, C[..., 2:4].numpy())])
    N, T = X.shape[:2]
    L = len(a.levels)
    vmse = np.full((N, T, L), np.nan, np.float32)
    psnr = np.full((N, T, L), np.nan, np.float32)
    targets = range(a.t_min, T) if a.every == 1 else sorted(set(range(a.t_min, T, a.every)) | set(np.nonzero((gap >= 33).any(0))[0]))
    for t in targets:
        for j, lev in enumerate(a.levels):
            for b0 in range(0, N, a.batch):
                x0 = X[b0:b0 + a.batch, :t + 1].to(dev)
                c = C[b0:b0 + a.batch, :t + 1].to(dev)
                if a.swap_older and t - a.swap_older >= 0:
                    other = (torch.arange(b0, b0 + len(x0)) + 1) % N
                    n_old = t - a.swap_older + 1                      # frames 0..t-K are at lag >= K
                    x0, c = x0.clone(), c.clone()
                    x0[:, :n_old] = X[other, :n_old].to(dev)
                    c[:, :n_old] = C[other, :n_old].to(dev)
                B = len(x0)
                u = torch.zeros(B, t + 1, device=dev)
                u[:, t] = lev
                al, si = [z[..., None, None, None] for z in alpha_sigma(u)]
                g = torch.Generator().manual_seed(a.seed * 1_000_003 + t * 101 + j * 7 + b0)
                eps = torch.randn(x0.shape, generator=g).to(dev)
                xt = al * x0 + si * eps
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    v = model(xt, u, c).float()
                v_t, x_t, x0_t = v[:, t], xt[:, t], x0[:, t]
                at, st = al[:, t], si[:, t]
                vmse[b0:b0 + B, t, j] = ((v_t - (at * eps[:, t] - st * x0_t)) ** 2).mean((1, 2, 3)).cpu().numpy()
                x0_hat = (at * x_t - st * v_t).clamp(-1, 1)
                mse = (((x0_hat - x0_t) / 2) ** 2).mean((1, 2, 3)).clamp_min(1e-10)   # images in [0, 1]
                psnr[b0:b0 + B, t, j] = (-10 * torch.log10(mse)).cpu().numpy()
        if t % 16 == 0:
            print(f"[memory_eval] t={t}/{T - 1}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f"{out}.npz", vmse=vmse, psnr=psnr, gap=gap, levels=np.array(a.levels))
    res = dict(ckpt=a.ckpt, step=ck["step"], weights="raw" if a.raw_weights else "ema", register_memory=mc.get("register_memory"),
               swap_older=a.swap_older,
               pattern=mc["pattern"], clips=N, clip_len=T, t_min=a.t_min,
               buckets=summarize(vmse, psnr, gap, a.levels, a.t_min))
    json.dump(res, open(f"{out}.json", "w"), indent=1)
    for name, r in res["buckets"].items():
        print(f"  {name:6s} frames {r['frames']:6d} clips {r['clips']:4d} | " + " ".join(
            f"u{u}: vmse {r[f'vmse_u{u}']:.5f} psnr {r[f'psnr_u{u}']:.2f}" for u in a.levels if r[f"vmse_u{u}"] is not None))


def compare(a):
    A, B = np.load(a.compare[0]), np.load(a.compare[1])
    assert (A["gap"] == B["gap"]).all(), "different clips"
    b = bucket_of(A["gap"])
    la, lb = a.labels or ["A", "B"]
    print(f"paired per clip, {la} - {lb} (mean ± SEM over clips with frames in the bucket)")
    for i, (name, _, _) in enumerate(BUCKETS):
        m = (b == i) & ~np.isnan(A["vmse"][..., 0]) & ~np.isnan(B["vmse"][..., 0])
        clips = np.nonzero(m.any(1))[0]
        row = [f"{name:6s} ({int(m.sum())} frames, {len(clips)} clips)"]
        for j, u in enumerate(A["levels"]):
            for key, scale in (("vmse", 100.0), ("psnr", 1.0)):
                d = np.array([(A[key][c, m[c], j] - B[key][c, m[c], j]).mean() / (B[key][c, m[c], j].mean() if key == "vmse" else 1.0)
                              for c in clips]) * scale
                if len(d) > 1:
                    row.append(f"u{u:g} {key} {d.mean():+.2f}{'%' if key == 'vmse' else ' dB'} ± {d.std(ddof=1) / np.sqrt(len(d)):.2f}")
        print("  " + " | ".join(row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--raw-weights", action="store_true")
    ap.add_argument("--register-memory", default=None, help="all | window | N (frames of registers the R layers see)")
    ap.add_argument("--clips", type=int, default=256)
    ap.add_argument("--clip-len", type=int, default=128)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--t-min", type=int, default=8)
    ap.add_argument("--every", type=int, default=1, help="evaluate every k-th frame (plus all frames with gap >= 33)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--swap-older", type=int, default=0, help="replace frames at lag >= K with another clip's (0: off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--labels", nargs=2)
    a = ap.parse_args()
    compare(a) if a.compare else run(a)


if __name__ == "__main__":
    main()
