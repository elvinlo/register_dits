"""Diagnostics of one checkpoint (notes/diagnostics_plan.md): D1 attention statistics, D2 linear probes,
D3 attention-path interventions. Inference only (EMA weights).

  python scripts/diagnose.py ~/runs/stage2_r4_long/lr_0.0003/ckpts/step0020000.pt --data ~/memory_maze \
      --out ~/diag/stage2_r4_long/step20000 [--what attention,probes,interventions]

Outputs in --out:
  meta.json            checkpoint, step, pattern, settings, git commit
  attention.npz        per layer: (heads, query group, frame distance, key type) attention mass; kinds; groups
  attention.json       per layer and query group: mass to own/past x patch/register (mean over heads)
  probes.json          test R^2 per (features, layer, target, lag), plus the model-free baselines
  interventions.json   v-MSE per cut and noise level, and the relative change vs no cut
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regdit.data import MemoryMazeClips                                          # noqa: E402
from regdit.diagnostics import (CUTS, GROUPS, AttentionStats, cut_vmse, register_features,  # noqa: E402
                                relative_pose, ridge_r2, thumbnails, traced_forward)
from regdit.diffusion import fixed_level_vmse                                    # noqa: E402
from regdit.model import DiTConfig, VideoDiT                                     # noqa: E402

LAGS = (0, 1, 2, 4, 8, 12, 16)
PROBE_FRAMES = (16, 20, 24, 28)


def loader(root, clip_len, n, batch, seed=0):
    ds = MemoryMazeClips(root, clip_len=clip_len, fixed=True, limit=n, seed=seed)
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2)


@torch.no_grad()
def attention(model, data, a, dev):
    T = 16
    lv = torch.zeros(T, device=dev)
    lv[-1] = 0.5
    st = AttentionStats(model.cfg, T, lv)
    for b in loader(data / "eval", T, a.attn_clips, a.batch):
        x, c = b["frames"].to(dev), b["cond"].to(dev)
        u = lv[None].expand(len(x), T)
        al, sg = [z[..., None, None, None] for z in (torch.cos(0.5 * torch.pi * u), torch.sin(0.5 * torch.pi * u))]
        g = torch.Generator().manual_seed(0)
        xt = al * x + sg * torch.randn(x.shape, generator=g).to(dev)
        traced_forward(model, xt, u, c, on_probs=st)
    res = st.result()
    summ = {}
    for i, r in res.items():                                     # r: (H, G, T, 2)
        m = r.mean(0)
        layer = {}
        for gi, g in enumerate(GROUPS):
            if m[gi].sum() == 0:
                continue
            past = m[gi, 1:].sum(0)
            dist = torch.arange(T, dtype=torch.float32)
            pm = m[gi, 1:].sum(1)
            layer[g] = dict(own_patch=float(m[gi, 0, 0]), own_reg=float(m[gi, 0, 1]), past_patch=float(past[0]),
                            past_reg=float(past[1]),
                            past_mean_distance=float((pm * dist[1:]).sum() / pm.sum()) if pm.sum() > 0 else None)
        summ[f"{i:02d}_{st.kinds[i]}"] = layer
    np.savez(a.out / "attention.npz", **{f"layer{i:02d}": r.numpy() for i, r in res.items()},
             kinds=np.array([st.kinds[i] for i in sorted(res)]), groups=np.array(GROUPS))
    json.dump(summ, open(a.out / "attention.json", "w"), indent=1)
    print(f"[attention] {len(res)} layers -> {a.out / 'attention.json'}")


@torch.no_grad()
def collect(model, root, n, a, dev, seed):
    feats, tg = {}, {"pose": {k: [] for k in LAGS}, "thumb": {k: [] for k in LAGS}}
    base = {"input": [], "input_window": []}
    clip_ids = []
    for b in loader(root, 32, n, a.batch, seed):
        x, c = b["frames"].to(dev), b["cond"].to(dev)
        f = register_features(model, x, c, PROBE_FRAMES)
        for k_, v in f.items():
            feats.setdefault(k_, []).append(v.cpu())                    # (B, F, L+1, D)
        th = thumbnails(x).cpu()                                           # (B, T, 192)
        cc = c.float().cpu()
        for k in LAGS:
            tg["pose"][k].append(torch.stack([relative_pose(cc, t, k) for t in PROBE_FRAMES], 1))
            tg["thumb"][k].append(torch.stack([th[:, t - k] for t in PROBE_FRAMES], 1))
        inp = torch.cat([th, cc], -1)                                      # (B, T, 196)
        base["input"].append(torch.stack([inp[:, t] for t in PROBE_FRAMES], 1))
        base["input_window"].append(torch.stack([inp[:, t - 7:t + 1].flatten(1) for t in PROBE_FRAMES], 1))
        clip_ids.append(b["traj"].repeat_interleave(len(PROBE_FRAMES)))
    flat = lambda z: torch.cat(z).flatten(0, 1)
    feats = {k: flat(v) for k, v in feats.items()}                         # (S, L+1, D)
    tg = {kind: {k: flat(v) for k, v in d.items()} for kind, d in tg.items()}
    base = {k: flat(v) for k, v in base.items()}
    return feats, tg, base, torch.cat(clip_ids)


def probes(model, data, a, dev):
    t0 = time.time()
    Ftr, Ytr, Btr, gtr = collect(model, data / "train", a.probe_train, a, dev, seed=0)
    Fte, Yte, Bte, _ = collect(model, data / "eval", a.probe_test, a, dev, seed=1)
    print(f"[probes] features: {len(gtr)} train / {len(Fte['patch'])} test samples ({time.time() - t0:.0f} s)")
    on = lambda z: z.to(dev)
    out = dict(lags=LAGS, frames=PROBE_FRAMES, n_train=len(gtr), n_test=len(Fte["patch"]), results=[])
    for kind in ("pose", "thumb"):
        for k in LAGS:
            yt, ye = on(Ytr[kind][k]), on(Yte[kind][k])
            for name in Btr:
                r = ridge_r2(on(Btr[name]), yt, gtr, on(Bte[name]), ye)
                out["results"].append(dict(features=name, layer=None, target=kind, lag=k, **r))
            for feat in Ftr:
                for layer in range(Ftr[feat].shape[1]):
                    r = ridge_r2(on(Ftr[feat][:, layer]), yt, gtr, on(Fte[feat][:, layer]), ye)
                    out["results"].append(dict(features=feat, layer=layer, target=kind, lag=k, **r))
        print(f"[probes] {kind} done ({time.time() - t0:.0f} s)")
    json.dump(out, open(a.out / "probes.json", "w"), indent=1)
    best = {}
    for r in out["results"]:
        key = (r["features"], r["target"], r["lag"])
        best[key] = max(best.get(key, -1e9), r["r2"])
    for kind in ("pose", "thumb"):
        print(f"[probes] {kind}: best test R^2 over layers, by lag {LAGS}")
        for feat in ("reg", "patch", "input", "input_window"):
            if (feat, kind, 0) in best:
                print(f"    {feat:>13}: " + " ".join(f"{best[(feat, kind, k)]:6.3f}" for k in LAGS))


@torch.no_grad()
def interventions(model, data, a, dev):
    cfg = model.cfg
    cuts = [()]
    if "R" in cfg.pattern:
        cuts += [("r_past",), ("r_swap",), ("r_skip",)]
    if "X" in cfg.pattern:
        if cfg.registers:
            cuts.append(("x_past_reg",))
        cuts += [("x_past_patch",), ("x_swap",)]
    if "R" in cfg.pattern and "X" in cfg.pattern:
        cuts.append(("r_swap", "x_swap"))                 # no correct past at all: the floor for using history
    levels = (0.2, 0.5, 0.8)
    err = {"+".join(c) or "none": {u: [] for u in levels} for c in cuts}
    check = None
    for b in loader(data / "eval", 32, a.cut_clips, a.batch):
        x, c = b["frames"].to(dev), b["cond"].to(dev)
        for u in levels:
            for cut in cuts:
                err["+".join(cut) or "none"][u].append(cut_vmse(model, x, c, u, 16, cut).cpu())
            if check is None:                      # the traced path must reproduce the model's own forward
                ref = fixed_level_vmse(model, x, c, u, 16).cpu()
                check = float((ref - err["none"][u][-1]).abs().max() / ref.abs().max())
    res = {"check_rel_diff_vs_model_forward": check, "clips": a.cut_clips, "n_ctx": 16, "vmse": {}, "rel_change": {}}
    for name, d in err.items():
        res["vmse"][name] = {str(u): float(torch.cat(v).mean()) for u, v in d.items()}
    for name in err:
        res["rel_change"][name] = {str(u): res["vmse"][name][str(u)] / res["vmse"]["none"][str(u)] - 1 for u in levels}
    json.dump(res, open(a.out / "interventions.json", "w"), indent=1)
    print(f"[interventions] traced vs model forward: rel diff {check:.2e}")
    for name in err:
        print(f"    {name:>13}: " + " ".join(f"u={u}: {res['vmse'][name][str(u)]:.5f} ({100 * res['rel_change'][name][str(u)]:+.1f}%)"
                                         for u in levels))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", required=True, help="folder with prepared/{train,eval}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--what", default="attention,probes,interventions")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--attn-clips", type=int, default=256)
    ap.add_argument("--probe-train", type=int, default=2048)
    ap.add_argument("--probe-test", type=int, default=512)
    ap.add_argument("--cut-clips", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    a.out = Path(a.out).expanduser()
    a.out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data).expanduser() / "prepared"
    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu")
    model = VideoDiT(DiTConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["ema"])
    model.to(dev).eval()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parents[1],
                                         text=True).strip()
    except Exception:
        commit = None
    json.dump(dict(ckpt=str(a.ckpt), step=ck["step"], pattern=model.cfg.pattern, registers=model.cfg.registers,
                   window=model.cfg.window, register_memory=model.cfg.register_memory, args=vars(a) | {"out": str(a.out)},
                   git_commit=commit, cuts_available=CUTS), open(a.out / "meta.json", "w"), indent=1)
    print(f"[diagnose] {a.ckpt} step {ck['step']} pattern {model.cfg.pattern} -> {a.out}")
    for w in a.what.split(","):
        t0 = time.time()
        dict(attention=attention, probes=probes, interventions=interventions)[w](model, data, a, dev)
        print(f"[diagnose] {w} took {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
