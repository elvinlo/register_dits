"""Compact mid-run health check of one or more training runs (reads only log.jsonl, config.yaml and eval/*.json).

  python scripts/monitor.py ~/runs/stage1_long/lr_0.0003 [more run dirs ...] [--window 5000]

Per run:
- progress: step, percent done, seconds per step, ETA, data-loading share, peak GPU memory;
- training loss: latest smoothed value, relative change over the last `--window` steps, and loss spikes (a logging
  window whose max step loss exceeds 3x its mean) with the step of the latest one;
- gradient norm: recent mean and max;
- validation (fixed held-out clips): latest raw and EMA loss and the EMA loss's relative change over the window.
  "PLATEAU?" is flagged below 2% improvement per window;
- quick evaluations of kept checkpoints: rollout and teacher-forced PSNR/LPIPS next to the copy-frame baselines;
- events: non-finite gradients, finished.
With several runs, a final table compares validation loss (EMA) at the steps they share.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import yaml


def rel(a, b):
    return (a - b) / b if b else float("nan")


def at_or_before(rows, step, key):
    c = [r for r in rows if r["step"] <= step and key in r]
    return c[-1][key] if c else None


def report(run: Path, window: int) -> dict:
    rows = [json.loads(l) for l in open(run / "log.jsonl")]
    cfg = yaml.safe_load(open(run / "config.yaml"))
    tr = [r for r in rows if "loss" in r and "val_loss" not in r]
    va = [r for r in rows if "val_ema_loss" in r]
    ev = [r for r in rows if "event" in r]
    total = cfg["train"]["steps"]
    out = dict(run=str(run), step=tr[-1]["step"] if tr else 0)
    print(f"\n=== {run}  [{cfg['model']['pattern']}, lr {cfg['train']['lr']:g}, seed {cfg['train'].get('seed', 0)}]")
    if not tr:
        print("  no training steps logged yet")
        return out
    last = tr[-1]
    recent = [r for r in tr if r["step"] > 1][-10:] or tr[-1:]   # step 1 includes one-off compilation time
    sps = sorted(r["sec_per_step"] for r in recent)[len(recent) // 2]
    eta_h = (total - last["step"]) * sps / 3600
    print(f"  progress  step {last['step']}/{total} ({100 * last['step'] / total:.1f}%) | {sps:.2f} s/step | "
          f"ETA {eta_h:.1f} h | data {100 * last.get('data_frac', 0):.0f}% | mem {last.get('peak_mem_gb', '-')} GB | "
          f"elapsed {last.get('elapsed_h', float('nan')):.1f} h")
    then = at_or_before(tr, last["step"] - window, "loss_smooth")
    ch = f"{100 * rel(last['loss_smooth'], then):+.1f}% over last {window}" if then else "n/a (too early)"
    spikes = [r for r in tr if r.get("loss_max", 0) > 3 * r["loss"]]
    sp = f"{len(spikes)} spike windows, latest at step {spikes[-1]['step']}" if spikes else "no spikes"
    print(f"  train     loss {last['loss_smooth']:.5f} (smoothed) | {ch} | {sp}")
    gn = [r["grad_norm"] for r in tr[-20:]]
    print(f"  gradnorm  recent mean {sum(gn) / len(gn):.4f}, max {max(r.get('grad_norm_max', r['grad_norm']) for r in tr[-20:]):.4f}")
    if va:
        v = va[-1]
        thenv = at_or_before(va, v["step"] - window, "val_ema_loss")
        if thenv:
            r_ = rel(v["val_ema_loss"], thenv)
            flag = "  PLATEAU?" if r_ > -0.02 else ""
            vch = f"EMA {100 * r_:+.1f}% over last {window}{flag}"
        else:
            vch = "trend n/a (too early)"
        lv = "/".join(f"{v[k]:.3f}" for k in sorted(v) if k.startswith("val_ema_vmse"))
        print(f"  val @{v['step']}  raw {v['val_loss']:.5f} | EMA {v['val_ema_loss']:.5f} | {vch} | EMA v-mse@0.2/0.5/0.8 {lv}")
        out.update(val=[(x["step"], x["val_ema_loss"]) for x in va])
    for f in sorted(glob.glob(str(run / "eval" / "step*.json"))):
        e = json.load(open(f))
        if "tf_psnr_mean" not in e:
            continue
        kind = "quick" if f.endswith("_quick.json") else "full "
        print(f"  eval {kind} @{e['step']:>6}  rollout PSNR {e['psnr_mean']:.2f} (copy {e['copy_psnr_mean']:.2f}) "
              f"LPIPS {e.get('lpips_mean', float('nan')):.3f} (copy {e.get('copy_lpips_mean', float('nan')):.3f}) | "
              f"teacher-forced PSNR {e['tf_psnr_mean']:.2f} (copy {e['copyprev_psnr_mean']:.2f}) "
              f"LPIPS {e.get('tf_lpips_mean', float('nan')):.3f} (copy {e.get('copyprev_lpips_mean', float('nan')):.3f})"
              f"  [{e['clips']} clips, {e['new']} frames]")
    bad = [r for r in ev if r["event"] == "nonfinite_grad"]
    marks = [r["event"] for r in ev if r["event"] in ("done", "resumed")]
    done = bool(marks) and marks[-1] == "done"     # a resumed run is running again until its next "done"
    print(f"  events    {'DONE' if done else 'running'}; non-finite gradients: {len(bad)}"
          + (f" (latest step {bad[-1]['step']})" if bad else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--window", type=int, default=5000, help="steps over which trends are measured")
    a = ap.parse_args()
    outs = [report(Path(r), a.window) for r in a.runs if (Path(r) / "log.jsonl").exists()]
    vals = [o for o in outs if o.get("val")]
    if len(vals) > 1:
        common = sorted(set.intersection(*[set(s for s, _ in o["val"]) for o in vals]))
        pick = [s for s in common if s % 5000 == 0] or common
        pick = pick[-6:]
        print("\n=== validation loss (EMA weights) at shared steps")
        print(f"  {'step':>8} " + " ".join(f"{Path(o['run']).parent.name + '/' + Path(o['run']).name:>28}" for o in vals))
        for s in pick:
            row = [dict(o["val"]).get(s, math.nan) for o in vals]
            print(f"  {s:>8} " + " ".join(f"{x:>28.5f}" for x in row))


if __name__ == "__main__":
    main()
