import numpy as np
import torch

from regdit.data import MemoryMazeClips, pose_features, prepare


def fake_npz(root, n=3, T=1001, seed=0):
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for k in range(n):
        ang = rng.uniform(0, 2 * np.pi, T)
        np.savez_compressed(
            root / f"traj{k:03d}.npz",
            image=rng.integers(0, 255, (T, 64, 64, 3), dtype=np.uint8),
            agent_pos=rng.uniform(1, 8, (T, 2)), agent_dir=np.stack([np.cos(ang), np.sin(ang)], -1),
            action=np.eye(6)[rng.integers(0, 6, T)], maze_layout=np.ones((T, 9, 9)),
            targets_pos=rng.uniform(1, 8, (T, 3, 2)), reward=np.zeros(T))


def test_prepare_and_clips(tmp_path):
    fake_npz(tmp_path / "raw", n=3, T=120)
    assert prepare(str(tmp_path / "raw"), str(tmp_path / "prep")) == 3
    ds = MemoryMazeClips(str(tmp_path / "prep"), clip_len=16, frame_skip=2)
    item = ds[1]
    assert item["frames"].shape == (16, 3, 64, 64) and item["cond"].shape == (16, 4)
    assert -1.0 <= item["frames"].min() and item["frames"].max() <= 1.0
    # frames match the source exactly (skip respected)
    raw = np.load(tmp_path / "raw" / "traj001.npz")
    idx = item["start"] + np.arange(16) * 2
    ref = torch.from_numpy(raw["image"][idx]).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
    assert torch.equal(item["frames"], ref)
    assert np.allclose(item["cond"].numpy(), pose_features(raw["agent_pos"][idx], raw["agent_dir"][idx], 9.0))
    # fixed mode is deterministic
    ev = MemoryMazeClips(str(tmp_path / "prep"), clip_len=16, fixed=True)
    assert ev[0]["start"] == ev[0]["start"]
