"""Frame-prediction evaluation: W real frames of context (with true poses), then generate the next frames.

  python -m regdit.evaluate runs/stage1_standard/last.pt [--clips 256 --context 8 --new 24 --steps 50]
Writes <run>/eval_<tag>.json with PSNR / SSIM / LPIPS per frame ahead (mean over clips), the overall means,
seconds per generated frame, and a PNG of a few clips (rows: ground truth, prediction).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import MemoryMazeClips
from .diffusion import generate
from .metrics import LPIPS, psnr, ssim
from .model import DiTConfig, VideoDiT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default=None, help="prepared eval split (default: the run's data.val)")
    ap.add_argument("--clips", type=int, default=256)
    ap.add_argument("--context", type=int, default=8)
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--raw-weights", action="store_true", help="use the raw model instead of the EMA")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save-videos", type=int, default=8, help="clips to save as PNG/MP4")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-teacher-forced", dest="teacher_forced", action="store_false",
                    help="skip the teacher-forced next-frame evaluation (halves the time)")
    a = ap.parse_args(argv)
    from .train import pick_device
    device = pick_device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu")
    cfg = ck["config"]
    model = VideoDiT(DiTConfig(**cfg["model"]))
    model.load_state_dict(ck["model" if a.raw_weights else "ema"])
    model.to(device).eval()
    dc = cfg["data"]
    ds = MemoryMazeClips(a.data or dc["val"], clip_len=a.context + a.new, frame_skip=dc["frame_skip"],
                         maze_size=dc.get("maze_size", 9.0), fixed=True, limit=a.clips)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2)
    lp = LPIPS(device)
    # Prediction sets, each (clips, new) per metric:
    #   rollout   the model generates all `new` frames from its own previous outputs (main metric)
    #   tf        teacher-forced: each frame is generated from the TRUE previous frames (per-frame accuracy,
    #             no compounding of the model's own errors)
    #   copy      trivial baseline for rollout: repeat the last real context frame
    #   copyprev  trivial baseline for tf: repeat the true previous frame
    sets = ["rollout", "copy"] + (["tf", "copyprev"] if a.teacher_forced else [])
    res = {s_: {k: [] for k in ("psnr", "ssim", "lpips")} for s_ in sets}
    n_frames, secs, shown, ids = 0, 0.0, [], []

    def score(name, pred, gt):
        res[name]["psnr"].append(psnr(pred, gt).cpu())
        res[name]["ssim"].append(ssim(pred, gt).cpu())
        l = lp(pred, gt)
        if l is not None:
            res[name]["lpips"].append(l.cpu())

    for bi, b in enumerate(dl):
        x, c = b["frames"].to(device), b["cond"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = generate(model, x[:, :a.context], c, a.new, steps=a.steps, guidance=a.guidance, seed=bi)
        if device.type == "cuda":
            torch.cuda.synchronize()
        secs += time.time() - t0
        n_frames += a.new
        gt = x[:, a.context:].float()
        pred = pred.float()
        score("rollout", pred, gt)
        score("copy", x[:, a.context - 1:a.context].float().expand_as(gt).contiguous(), gt)
        tf = None
        if a.teacher_forced:
            tf = []
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for i in range(a.new):
                    T = a.context + i
                    tf.append(generate(model, x[:, :T], c[:, :T + 1], 1, steps=a.steps, guidance=a.guidance,
                                       seed=10_000 + 100 * bi + i)[:, 0])
            tf = torch.stack(tf, 1).float()
            score("tf", tf, gt)
            score("copyprev", x[:, a.context - 1:-1].float(), gt)
        ids += [(int(t), int(s0)) for t, s0 in zip(b["traj"], b["start"])]
        if sum(len(z[0]) for z in shown) < a.save_videos:
            shown.append((x[:, :a.context].float().cpu(), gt.cpu(), pred.cpu(), None if tf is None else tf.cpu()))
    from .flops import flops_per_frame
    mcfg = DiTConfig(**cfg["model"])
    out = dict(ckpt=a.ckpt, step=ck["step"], run=cfg["name"], pattern=cfg["model"]["pattern"],
               register_memory=cfg["model"].get("register_memory", "window"), clips=len(ds), context=a.context,
               new=a.new, steps=a.steps, guidance=a.guidance, ema=not a.raw_weights, batch=a.batch,
               device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               sec_per_frame_per_batch=secs / max(n_frames, 1),
               gflops_per_frame_step=flops_per_frame(mcfg, a.context + a.new - 1) / 1e9)
    per_clip = {}
    for set_name, mets in res.items():
        prefix = "" if set_name == "rollout" else f"{set_name}_"    # rollout keeps the plain names (psnr_mean, ...)
        for k, v in mets.items():
            if v:
                allv = torch.cat(v)                         # (clips, new)
                per_clip[f"{prefix}{k}"] = allv.numpy()
                per = allv.mean(0)
                out[f"{prefix}{k}_per_frame"] = [round(float(z), 4) for z in per]
                out[f"{prefix}{k}_mean"] = round(float(per.mean()), 4)
                clip_means = allv.mean(1)
                out[f"{prefix}{k}_sem"] = round(float(clip_means.std() / max(len(clip_means), 1) ** 0.5), 4)
    tag = f"_{a.tag}" if a.tag else ""
    run_dir = Path(a.ckpt).parent if Path(a.ckpt).parent.name != "ckpts" else Path(a.ckpt).parent.parent
    edir = run_dir / "eval"
    edir.mkdir(exist_ok=True)
    name = f"step{ck['step']:07d}{tag}"
    json.dump(out, open(edir / f"{name}.json", "w"), indent=1)
    np.savez_compressed(edir / f"{name}_perclip.npz", traj_start=np.array(ids), **per_clip)
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("_per_frame")}))
    print(table(out))
    if shown:
        save_media(shown, edir / name, a.save_videos)
    print(f"[eval] -> {edir / name}.json")


def table(out) -> str:
    """Readable comparison of the model against the trivial baselines (mean / first frame / last frame)."""
    lines = [f"{'':28s}{'PSNR mean/first/last':>24s}{'SSIM mean':>11s}{'LPIPS mean/first/last':>26s}"]
    for prefix, label in (("", "model rollout"), ("copy_", "  copy last context frame"),
                          ("tf_", "model teacher-forced"), ("copyprev_", "  copy true previous frame")):
        if f"{prefix}psnr_mean" not in out:
            continue
        p = out[f"{prefix}psnr_per_frame"]
        row = f"{label:28s}{out[f'{prefix}psnr_mean']:>10.2f} /{p[0]:6.2f} /{p[-1]:6.2f}{out[f'{prefix}ssim_mean']:>11.3f}"
        if f"{prefix}lpips_mean" in out:
            l = out[f"{prefix}lpips_per_frame"]
            row += f"{out[f'{prefix}lpips_mean']:>12.3f} /{l[0]:6.3f} /{l[-1]:6.3f}"
        lines.append(row)
    return "\n".join(lines)


def save_media(shown, stem: Path, n: int):
    """PNG grid (per clip: ground truth, rollout, teacher-forced rows) and an MP4: context, then ground truth /
    rollout / teacher-forced stacked."""
    from PIL import Image
    ctx = torch.cat([z[0] for z in shown])[:n]
    gt = torch.cat([z[1] for z in shown])[:n]
    pr = torch.cat([z[2] for z in shown])[:n]
    tf = torch.cat([z[3] for z in shown])[:n] if shown[0][3] is not None else None
    sets = [gt, pr] + ([tf] if tf is not None else [])
    to = lambda z: ((z.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()   # (T, H, W, 3)
    rows = [np.concatenate(list(to(v[i])), 1) for i in range(min(4, gt.shape[0])) for v in sets]
    Image.fromarray(np.concatenate(rows, 0)).save(f"{stem}_samples.png")
    try:
        import imageio.v2 as iio
        frames = []
        for t in range(ctx.shape[1] + gt.shape[1]):
            tiles = []
            for i in range(gt.shape[0]):
                if t < ctx.shape[1]:
                    col = [to(ctx[i, t:t + 1])[0]] * len(sets)
                else:
                    col = [to(v[i, t - ctx.shape[1]:][:1])[0] for v in sets]
                tiles.append(np.concatenate(col, 0))
            frames.append(np.concatenate(tiles, 1).repeat(3, 0).repeat(3, 1))
        iio.mimwrite(f"{stem}_samples.mp4", frames, fps=4, codec="libx264", quality=8, macro_block_size=1)
    except Exception as e:  # pragma: no cover
        print("[eval] video skipped:", repr(e))


if __name__ == "__main__":
    main()
