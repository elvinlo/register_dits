"""Train one model configuration per learning rate, then evaluate it on held-out Memory Maze trajectories.

One script, one GPU. Used for the stage-1 learning-rate sweep, the stage-2 stability check and the long runs.
For each learning rate: train (resumable), then for the final checkpoint and every kept checkpoint compute the test
loss and the generation metrics (rollout, teacher-forced, copy-frame baselines) and save samples. Ends with a
summary table and plots.

  python scripts/baseline.py --data $DATA --out $RUNS/stage1_lr_sweep --download             # first time
  python scripts/baseline.py --data $DATA --out $RUNS/stage1_lr_sweep                        # 1e-4, 2e-4, 3e-4 x 5k
  python scripts/baseline.py --config configs/stage2_r2.yaml --data $DATA --out $RUNS/stage2_check --lrs 2e-4
  python scripts/baseline.py --data $DATA --out $RUNS/stage1_long --lrs 2e-4 --steps 50000 --keep-every 10000
  # pin to one GPU of several:  CUDA_VISIBLE_DEVICES=1 python scripts/baseline.py ...
Run inside tmux (or with nohup); console output is also saved to <out>/console*.log.

Data layout: --data holds prepared/{train,eval}. With --download, the eval archive and --parts training archives
are downloaded into --data/raw_* and converted first (skipped if already there).

Everything is written under --out (one subfolder per learning rate) and is resumable: rerunning the same command
skips finished training and evaluations (and adds evaluations missing from older runs).
  <out>/lr_<lr>/log.jsonl, config.yaml, run_info_*.json, last.pt, ckpts/   training log and checkpoints
  <out>/lr_<lr>/eval/step<N>.json, _perclip.npz, _samples.png/mp4          generation metrics and samples
  <out>/lr_<lr>/eval/step<N>_testloss.json                                 test loss on held-out clips
  <out>/summary/summary.md, curves.png, eval_vs_horizon.png, results.json  table and plots across runs
  <out>/console_<time>.log                                                  everything printed to the console
Send me: bash scripts/pack_results.sh <out> results.tgz   (no checkpoints, a few MB)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from regdit import evaluate, train  # noqa: E402
from regdit.data import MemoryMazeClips, prepare  # noqa: E402
from regdit.diffusion import DiffusionConfig  # noqa: E402
from regdit.model import DiTConfig, VideoDiT  # noqa: E402


class Tee:
    """Duplicate a stream into a log file."""

    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, x):
        self.stream.write(x)
        self.f.write(x)
        self.f.flush()

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False


def ensure_data(data: Path, download: bool, parts, workers: int):
    for split, archives in (("eval", ["eval"]), ("train", parts)):
        prep = data / "prepared" / split
        if (prep / "meta.npz").exists():
            continue
        raw = data / f"raw_{split}"
        if download:
            subprocess.run([sys.executable, str(ROOT / "scripts" / "download_memory_maze.py"), "--parts", *archives,
                            "--out", str(raw)], check=True)
        if not raw.exists():
            sys.exit(f"missing {prep} and {raw}: run with --download, or prepare the data first")
        prepare(str(raw), str(prep), workers=workers)


@torch.no_grad()
def test_loss(ckpt: Path, eval_dir: Path, clips: int, clip_len: int, batch: int) -> dict:
    """Training objective and fixed-noise-level errors on `clips` held-out clips, for EMA and raw weights."""
    device = train.pick_device()
    ck = torch.load(ckpt, map_location="cpu")
    cfg = ck["config"]
    ds = MemoryMazeClips(str(eval_dir), clip_len=clip_len, frame_skip=cfg["data"]["frame_skip"],
                         maze_size=cfg["data"].get("maze_size", 9.0), fixed=True, limit=clips)
    batches = list(DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2))
    out = dict(step=ck["step"], clips=len(ds), clip_len=clip_len)
    for key in ("ema", "model"):
        m = VideoDiT(DiTConfig(**cfg["model"]))
        m.load_state_dict(ck[key])
        m.to(device)
        res = train.val_metrics(m, batches, DiffusionConfig(**cfg.get("diffusion", {})), device,
                                amp=device.type == "cuda")
        out.update({f"{'ema' if key == 'ema' else 'raw'}_{k}": round(v, 6) for k, v in res.items()})
    return out


def evaluate_ckpt(ckpt: Path, run: Path, a, eval_dir: Path) -> dict:
    """Test loss + generation metrics for one checkpoint (cached on disk)."""
    step = torch.load(ckpt, map_location="cpu")["step"]
    edir = run / "eval"
    edir.mkdir(exist_ok=True)
    tl_path = edir / f"step{step:07d}_testloss.json"
    if not tl_path.exists():
        print(f"===== {run.name} @ {step}: test loss on {a.eval_clips} held-out clips =====", flush=True)
        json.dump(test_loss(ckpt, eval_dir, a.eval_clips, a.clip_len, batch=16), open(tl_path, "w"), indent=1)
    tl = json.load(open(tl_path))
    ev_path = edir / f"step{step:07d}.json"
    if not ev_path.exists() or "tf_psnr_mean" not in json.load(open(ev_path)):
        print(f"===== {run.name} @ {step}: generate {a.gen_clips} clips (8 context -> 24 frames) =====", flush=True)
        evaluate.main([str(ckpt), "--data", str(eval_dir), "--clips", str(a.gen_clips), "--context", "8",
                       "--new", "24", "--steps", str(a.gen_steps), "--batch", "32", "--save-videos", "8"])
    ev = json.load(open(ev_path))
    g = lambda k: ev.get(k)
    return dict(run=run.name, step=step, test_loss_ema=tl["ema_loss"], test_loss_raw=tl["raw_loss"],
                **{k: tl[k] for k in tl if k.startswith("ema_vmse")},
                psnr=g("psnr_mean"), ssim=g("ssim_mean"), lpips=g("lpips_mean"),
                psnr_first=ev["psnr_per_frame"][0], psnr_last=ev["psnr_per_frame"][-1],
                copy_psnr=g("copy_psnr_mean"), copy_lpips=g("copy_lpips_mean"),
                tf_psnr=g("tf_psnr_mean"), tf_ssim=g("tf_ssim_mean"), tf_lpips=g("tf_lpips_mean"),
                copyprev_psnr=g("copyprev_psnr_mean"), copyprev_lpips=g("copyprev_lpips_mean"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "stage1.yaml"))
    ap.add_argument("--data", required=True, help="folder with prepared/{train,eval} (or raw_* with --download)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--parts", nargs="+", default=["train0"], help="training archives to download (~9.4 GB each)")
    ap.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 2e-4, 3e-4])
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--keep-every", type=int, default=0, help="keep (and evaluate) a checkpoint every N steps")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1, help="use 2 on 40 GB GPUs if batch 64 runs out of memory")
    ap.add_argument("--clip-len", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-clips", type=int, default=256)
    ap.add_argument("--gen-clips", type=int, default=64, help="clips for generation metrics (slower than loss)")
    ap.add_argument("--gen-steps", type=int, default=50, help="sampling steps per generated frame")
    ap.add_argument("--set", nargs="*", default=[], help="extra config overrides, e.g. train.compile=true")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"console_{time.strftime('%Y%m%d-%H%M%S')}.log", "w")
    sys.stdout, sys.stderr = Tee(sys.stdout, logf), Tee(sys.stderr, logf)
    print("[baseline] " + " ".join(sys.argv))
    t_start = time.time()
    ensure_data(data, a.download, a.parts, a.workers)
    eval_dir = data / "prepared" / "eval"
    results = []
    for lr in a.lrs:
        name = f"lr_{lr:g}"
        run = out / name
        done = (run / "last.pt").exists() and torch.load(run / "last.pt", map_location="cpu")["step"] >= a.steps
        if done:     # finished runs are only (re-)evaluated; their own saved config is kept
            print(f"\n===== {name}: already trained to {a.steps} steps; evaluating =====", flush=True)
        else:
            print(f"\n===== {name}: train {a.steps} steps ({Path(a.config).name}) =====", flush=True)
            train.main([a.config, f"name={name}", f"run_dir={out}",
                        f"data.train={data / 'prepared' / 'train'}", f"data.val={eval_dir}",
                        f"data.clip_len={a.clip_len}", f"data.workers={a.workers}",
                        f"train.lr={lr}", f"train.steps={a.steps}", f"train.batch={a.batch}",
                        f"train.grad_accum={a.grad_accum}", f"train.warmup={min(5000, max(1, a.steps // 5))}",
                        f"train.ema={0.999 if a.steps <= 20000 else 0.9999}", "train.resume=true",
                        f"train.val_every={max(1, min(2000, a.steps // 10))}",
                        f"train.ckpt_every={max(1, min(5000, a.steps // 5))}", f"train.keep_every={a.keep_every}",
                        *a.set])
        ckpts = sorted((run / "ckpts").glob("step*.pt")) + [run / "last.pt"]
        seen = set()
        for ck in ckpts:
            r = evaluate_ckpt(ck, run, a, eval_dir)
            if r["step"] not in seen:
                seen.add(r["step"])
                results.append(dict(lr=lr, **r))
    (out / "summary").mkdir(exist_ok=True)
    json.dump(dict(results=results, args=vars(a), hours=round((time.time() - t_start) / 3600, 2)),
              open(out / "summary" / "results.json", "w"), indent=1)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "summarize.py"), str(out)], check=False)
    print("\n===== results on held-out trajectories =====")
    for r in results:
        print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    print(f"\nsamples: {out}/lr_*/eval/*_samples.png   plots: {out}/summary/*.png")


if __name__ == "__main__":
    main()
