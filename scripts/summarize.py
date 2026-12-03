"""Collect every run under a runs directory into one Markdown table and comparison plots.

  python scripts/summarize.py $RUNS [--out $RUNS/summary]
Reads <run>/config.yaml, run_info_*.json, log.jsonl and eval/*.json. Writes summary.md, summary.json and PNG plots:
validation loss (EMA weights) vs step, training loss vs step, throughput, and PSNR/SSIM/LPIPS vs frames ahead.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np


def load_run(d: Path) -> dict:
    log = [json.loads(l) for l in open(d / "log.jsonl")] if (d / "log.jsonl").exists() else []
    infos = sorted(d.glob("run_info_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
    info = json.load(open(infos[0])) if infos else {}
    evals = [json.load(open(f)) for f in sorted((d / "eval").glob("step*.json"))
             if f.stem.split("_")[0] == f.stem] if (d / "eval").exists() else []      # full evals only (not _quick / _testloss)
    train = [r for r in log if "loss" in r and "step" in r]
    val = [r for r in log if "val_ema_loss" in r]
    return dict(name=d.name, info=info, train=train, val=val, evals=evals,
                done=[r["event"] for r in log if r.get("event") in ("done", "resumed")][-1:] == ["done"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.runs)
    out = Path(a.out or root / "summary")
    out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(Path(p).parent) for p in sorted(glob.glob(str(root / "*" / "log.jsonl")))]
    rows, js = [], []
    for r in runs:
        last_v = r["val"][-1] if r["val"] else {}
        steady = r["train"][len(r["train"]) // 2:] or r["train"]
        med = lambda k: float(np.median([x[k] for x in steady if k in x])) if any(k in x for x in steady) else None
        ev = r["evals"][-1] if r["evals"] else {}
        s = dict(run=r["name"], pattern=r["info"].get("pattern"), params_M=round(r["info"].get("params", 0) / 1e6, 2),
                 gpu=r["info"].get("gpu"), step=r["train"][-1]["step"] if r["train"] else 0, done=r["done"],
                 val_ema_loss=last_v.get("val_ema_loss"), **{k: last_v.get(k) for k in last_v if "vmse" in k and "ema" in k},
                 sec_per_step=med("sec_per_step"), tokens_per_s=med("tokens_per_s"), data_frac=med("data_frac"),
                 peak_mem_gb=max([x.get("peak_mem_gb", 0) for x in r["train"]] or [0]),
                 gflops_per_frame=round(r["info"].get("flops_per_frame", 0) / 1e9, 3),
                 eval_step=ev.get("step"), psnr=ev.get("psnr_mean"), psnr_sem=ev.get("psnr_sem"),
                 ssim=ev.get("ssim_mean"), lpips=ev.get("lpips_mean"),
                 copy_psnr=ev.get("copy_psnr_mean"), copy_lpips=ev.get("copy_lpips_mean"),
                 tf_psnr=ev.get("tf_psnr_mean"), tf_lpips=ev.get("tf_lpips_mean"),
                 copyprev_psnr=ev.get("copyprev_psnr_mean"), copyprev_lpips=ev.get("copyprev_lpips_mean"),
                 sec_per_frame_per_batch=ev.get("sec_per_frame_per_batch"))
        js.append(s)
        fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
        rows.append("| " + " | ".join(fmt(s[k]) for k in s) + " |")
    if js:
        hdr = "| " + " | ".join(js[0].keys()) + " |\n|" + "---|" * len(js[0]) + "\n"
        (out / "summary.md").write_text(hdr + "\n".join(rows) + "\n")
        json.dump(js, open(out / "summary.json", "w"), indent=1)
        print(hdr + "\n".join(rows))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("plots skipped:", e)
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for r in runs:
        if r["val"]:
            ax[0].plot([v["step"] for v in r["val"]], [v["val_ema_loss"] for v in r["val"]], label=r["name"])
        if r["train"]:
            st = np.array([t["step"] for t in r["train"]])
            ls = np.array([t["loss"] for t in r["train"]])
            k = max(1, len(ls) // 50)
            ax[1].plot(st[k - 1:], np.convolve(ls, np.ones(k) / k, "valid"), label=r["name"])
            ax[2].plot(st, [t.get("tokens_per_s", np.nan) for t in r["train"]], label=r["name"])
    for x, t in zip(ax, ["val loss (EMA weights)", "train loss (smoothed)", "tokens / s"]):
        x.set_title(t); x.set_xlabel("step"); x.legend(fontsize=7)
    ax[0].set_yscale("log"); ax[1].set_yscale("log")
    plt.tight_layout(); plt.savefig(out / "curves.png", dpi=120); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for r in runs:
        if r["evals"]:
            ev = r["evals"][-1]
            for x, k in zip(ax, ("psnr", "ssim", "lpips")):
                for prefix, style, lab in (("", "-", "rollout"), ("tf_", "--", "teacher-forced")):
                    if f"{prefix}{k}_per_frame" in ev:
                        x.plot(range(1, len(ev[f"{prefix}{k}_per_frame"]) + 1), ev[f"{prefix}{k}_per_frame"], style,
                               label=f"{r['name']} @ {ev['step']} {lab}")
    if runs and any(r["evals"] for r in runs):                     # trivial baselines (same clips for every run)
        ev = next(r["evals"][-1] for r in runs if r["evals"])
        for x, k in zip(ax, ("psnr", "ssim", "lpips")):
            for prefix, lab in (("copy_", "copy last context frame"), ("copyprev_", "copy true previous frame")):
                if f"{prefix}{k}_per_frame" in ev:
                    x.plot(range(1, len(ev[f"{prefix}{k}_per_frame"]) + 1), ev[f"{prefix}{k}_per_frame"], ":",
                           color="gray" if prefix == "copy_" else "black", label=lab)
    for x, k in zip(ax, ("PSNR (dB)", "SSIM", "LPIPS")):
        x.set_title(k + " vs frames ahead"); x.set_xlabel("frames ahead"); x.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out / "eval_vs_horizon.png", dpi=120); plt.close()
    print(f"[summarize] -> {out}")


if __name__ == "__main__":
    main()
