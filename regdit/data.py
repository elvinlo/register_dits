"""Memory Maze data: convert the released NPZ trajectories into memory-mappable arrays, then sample clips.

Released format (github.com/jurgisp/memory-maze): one NPZ per trajectory with leading time dimension 1001:
  image (1001, 64, 64, 3) uint8 first-person view; agent_pos (1001, 2) float, global maze coordinates;
  agent_dir (1001, 2) float unit vector; plus action, maze_layout, targets_pos, ... (kept for later analyses).

`prepare` writes, per trajectory, `<name>.npy` (uint8 frames, uncompressed so clips can be read without
decompressing the whole episode) and one `meta.npz` with poses for all trajectories of a split.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

KEEP = ("agent_pos", "agent_dir", "action", "maze_layout", "targets_pos")


def _convert(args):
    f, frames_dir = args
    ep = np.load(f)
    name = Path(f).stem
    np.save(Path(frames_dir) / f"{name}.npy", ep["image"])
    return name, {k: ep[k] for k in KEEP}


def prepare(src_dir: str, out_dir: str, limit: int = 0, workers: int = 1) -> int:
    """Convert NPZ trajectories under src_dir (searched recursively) into out_dir/{frames/*.npy, meta.npz}."""
    files = sorted(glob.glob(os.path.join(src_dir, "**", "*.npz"), recursive=True))
    if limit:
        files = files[:limit]
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    jobs = [(f, str(out / "frames")) for f in files]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            results = []
            for k, r in enumerate(pool.imap(_convert, jobs, chunksize=4)):
                results.append(r)
                if k % 500 == 0:
                    print(f"[prepare] {k + 1}/{len(files)}", flush=True)
    else:
        results = [_convert(j) for j in jobs]
    names = [r[0] for r in results]
    meta = {k: np.stack([r[1][k] for r in results]) for k in KEEP}
    np.savez(out / "meta.npz", names=np.array(names), **meta)
    print(f"[prepare] wrote {len(names)} trajectories to {out}")
    return len(names)


def pose_features(pos: np.ndarray, direction: np.ndarray, maze_size: float) -> np.ndarray:
    """(T, 2) position + (T, 2) heading -> (T, 4) conditioning: position scaled to [-1, 1], heading unit vector."""
    p = pos / maze_size * 2.0 - 1.0
    return np.concatenate([p, direction], -1).astype(np.float32)


class MemoryMazeClips(Dataset):
    """Random clips of `clip_len` frames (after `frame_skip`) from prepared trajectories.

    Returns frames as float32 in [-1, 1], shape (T, 3, 64, 64), and pose conditioning (T, 4).
    `index` controls determinism: with `fixed=True` the clip start is a function of the index (evaluation)."""

    def __init__(self, root: str, clip_len: int = 32, frame_skip: int = 1, maze_size: float = 9.0,
                 fixed: bool = False, limit: int = 0, seed: int = 0):
        self.root = Path(root)
        m = np.load(self.root / "meta.npz")
        self.names = list(m["names"])[: limit or None]
        self.pos = m["agent_pos"][: len(self.names)]
        self.dir = m["agent_dir"][: len(self.names)]
        self.clip_len, self.skip, self.maze_size = clip_len, frame_skip, maze_size
        self.span = (clip_len - 1) * frame_skip + 1
        self.n_steps = self.pos.shape[1]
        if self.span > self.n_steps:
            raise ValueError(f"clip span {self.span} exceeds trajectory length {self.n_steps}")
        self.fixed, self.seed = fixed, seed
        self._mm: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.names)

    def _frames(self, i: int) -> np.ndarray:
        if i not in self._mm:   # opened lazily per worker process
            self._mm[i] = np.load(self.root / "frames" / f"{self.names[i]}.npy", mmap_mode="r")
        return self._mm[i]

    def clip(self, i: int, start: int):
        idx = start + np.arange(self.clip_len) * self.skip
        frames = np.asarray(self._frames(i)[idx])                      # (T, 64, 64, 3) uint8
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
        cond = torch.from_numpy(pose_features(self.pos[i][idx], self.dir[i][idx], self.maze_size))
        return x, cond

    def __getitem__(self, i: int):
        hi = self.n_steps - self.span
        if self.fixed:
            start = int(np.random.default_rng(self.seed + i).integers(0, hi + 1))
        else:
            start = int(np.random.randint(0, hi + 1))
        x, cond = self.clip(i, start)
        return dict(frames=x, cond=cond, traj=i, start=start)


def main(argv: Optional[list] = None):
    ap = argparse.ArgumentParser(description="Convert Memory Maze NPZ trajectories for clip sampling")
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    prepare(a.src, a.out, a.limit, a.workers)


if __name__ == "__main__":
    main()
