"""Q2 diagnostics of the register-window fine-tunes: where the R layers look, and what the registers hold.

  python scripts/q2_diagnose.py CKPT --data ~/memory_maze/prepared --out ~/q2diag/<name> [--raw-weights]
      [--what attention,probes]

attention: on 128-frame held-out clips, for target frames t >= 65 (frames 0..t-1 clean, frame t at noise 0.5), the
  attention of frame t's 8 registers in every R layer, recomputed from the layer's own queries and keys (a forward
  pre-hook; the model's forward itself is unchanged), averaged over heads and the 8 query registers and binned by the
  lag of the key frame: 0 (own frame), 1-7, 8-15, 16+. Targets: far revisits (gap since the view was last seen in a
  separate visit >= 64) and first visits, up to --attn-per-clip of each per clip. Writes attention.json (mean ± SEM
  over clips per group, layer and bin) and attention.npz (per target).
probes: clean 128-frame clips through the model; features are the 8 registers of frame t (concatenated, 3072-d)
  after every R layer. Ridge probes, trained on training trajectories and tested on held-out ones (other mazes):
    thumb_k / pose_k: 8x8 thumbnail / pose relative to frame t of frame t-k, k in LAGS, t in PROBE_T (test R^2)
    revisit: is frame t a far revisit (gap >= 64) or a first visit, t >= 65 (test AUC of the ridge score)
  The same probes on the model-free input of frame t (its thumbnail and pose) give the baseline. With an 8-frame
  register window the registers cannot hold anything from 64+ frames back (chained reach 63), so the 8-frame arm is
  the no-memory reference for the revisit probe.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_eval import revisit_gaps  # noqa: E402
from regdit.data import MemoryMazeClips  # noqa: E402
from regdit.diagnostics import relative_pose, ridge_r2  # noqa: E402
from regdit.diffusion import alpha_sigma  # noqa: E402
from regdit.model import DiTConfig, VideoDiT, apply_rope, modulate  # noqa: E402

BINS = (("0", 0, 0), ("1-7", 1, 7), ("8-15", 8, 15), ("16+", 16, 10 ** 9))
LAGS = (0, 8, 16, 32, 64)
PROBE_T = tuple(range(68, 128, 4))


def load_model(a, dev):
    ck = torch.load(a.ckpt, map_location="cpu")
    model = VideoDiT(DiTConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model" if a.raw_weights else "ema"])
    return model.to(dev).eval(), ck


def load_clips(root, n, clip_len, ms, seed):
    ds = MemoryMazeClips(str(root), clip_len=clip_len, maze_size=ms, fixed=True, limit=n, seed=seed)
    xs, cs = zip(*[(it["frames"], it["cond"]) for it in (ds[i] for i in range(len(ds)))])
    X, C = torch.stack(xs), torch.stack(cs)
    pos = ((C[..., :2].numpy() + 1) / 2) * ms
    gap = np.stack([revisit_gaps(p, d) for p, d in zip(pos, C[..., 2:4].numpy())])
    return X, C, gap


# ----------------------------------------------------------------------------- attention by lag
class LastFrameRegisterAttention:
    """Pre-hooks on the R blocks: attention of the LAST frame's registers to every key frame, (B, T) per layer."""

    def __init__(self, model):
        self.model, self.out, self.hooks = model, {}, []
        for i, blk in enumerate(model.blocks):
            if blk.kind == "R":
                self.hooks.append(blk.register_forward_pre_hook(self._hook(i, blk)))

    def _hook(self, i, blk):
        def f(mod, args):
            x, c, cos, sin, mask = args[:5]
            B, T, R, D = x.shape
            s1, sc1 = blk.ada(c)[:, :, None].chunk(6, -1)[:2]
            h = modulate(blk.norm1(x), s1, sc1).reshape(B, T * R, D)
            at = blk.attn
            H, Dh = at.heads, D // at.heads
            q, k, _ = at.qkv(h).view(B, T * R, 3, H, Dh).permute(2, 0, 3, 1, 4)
            q, k = apply_rope(at.qn(q), cos, sin), apply_rope(at.kn(k), cos, sin)
            s = (q[:, :, -R:].float() @ k.float().transpose(-1, -2)) / math.sqrt(Dh)       # (B, H, R, T*R)
            p = s.masked_fill(~mask[-R:], float("-inf")).softmax(-1)
            self.out[i] = p.view(B, H, R, T, R).sum(-1).mean((1, 2)).cpu()                 # (B, T)
        return f

    def remove(self):
        for h in self.hooks:
            h.remove()


@torch.no_grad()
def attention(model, a, dev, ms):
    X, C, gap = load_clips(Path(a.data) / "eval", a.clips, 128, ms, seed=0)
    N, T = gap.shape
    rng = np.random.default_rng(0)
    targets = []
    for n in range(N):
        for grp, m in (("revisit64", gap[n] >= 64), ("first", gap[n] == -1)):
            ts = np.nonzero(m & (np.arange(T) >= 65))[0]
            for t in rng.choice(ts, min(len(ts), a.attn_per_clip), replace=False):
                targets.append((n, int(t), grp))
    hook = LastFrameRegisterAttention(model)
    rows = []
    try:
        for j, (n, t, grp) in enumerate(targets):
            x0, c = X[n:n + 1, :t + 1].to(dev), C[n:n + 1, :t + 1].to(dev)
            u = torch.zeros(1, t + 1, device=dev)
            u[:, t] = 0.5
            al, si = [z[..., None, None, None] for z in alpha_sigma(u)]
            g = torch.Generator().manual_seed(n * 1000 + t)
            xt = al * x0 + si * torch.randn(x0.shape, generator=g).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                model(xt, u, c)
            lag = t - torch.arange(t + 1)
            per_layer = []
            for i in sorted(hook.out):
                pf = hook.out[i][0]
                per_layer.append([float(pf[(lag >= lo) & (lag <= hi)].sum()) for _, lo, hi in BINS])
            rows.append(dict(clip=n, t=t, group=grp, gap=int(gap[n, t]), bins=per_layer))
            if j % 200 == 0:
                print(f"[attention] {j}/{len(targets)}", flush=True)
    finally:
        layers = sorted(hook.out)
        hook.remove()
    arr = np.array([r["bins"] for r in rows])                                              # (S, layers, bins)
    grp = np.array([r["group"] for r in rows])
    clip = np.array([r["clip"] for r in rows])
    summ = {}
    for g in ("revisit64", "first"):
        m = grp == g
        cl = np.unique(clip[m])
        per_clip = np.stack([arr[m & (clip == c)].mean(0) for c in cl])                   # (clips, layers, bins)
        summ[g] = dict(targets=int(m.sum()), clips=len(cl), layers=[
            {b: dict(mean=float(per_clip[:, li, bi].mean()), sem=float(per_clip[:, li, bi].std(ddof=1) / np.sqrt(len(cl))))
             for bi, (b, _, _) in enumerate(BINS)} for li in range(len(layers))])
    both = sorted(set(clip[grp == "revisit64"]) & set(clip[grp == "first"]))
    d = np.stack([arr[(grp == "revisit64") & (clip == c)].mean(0) - arr[(grp == "first") & (clip == c)].mean(0) for c in both])
    summ["revisit64_minus_first"] = dict(clips=len(both), layers=[
        {b: dict(mean=float(d[:, li, bi].mean()), sem=float(d[:, li, bi].std(ddof=1) / np.sqrt(len(both))))
         for bi, (b, _, _) in enumerate(BINS)} for li in range(len(layers))])
    summ["r_layers"] = layers
    json.dump(summ, open(a.out / "attention.json", "w"), indent=1)
    np.savez(a.out / "attention.npz", bins=arr, group=grp, clip=clip, t=np.array([r["t"] for r in rows]),
             gap=np.array([r["gap"] for r in rows]), layers=np.array(layers))
    print("[attention] mean attention of frame t's registers by key-frame lag (layers in order), mean over clips")
    for g in ("revisit64", "first", "revisit64_minus_first"):
        print(f"  {g}:")
        for li, L in enumerate(summ[g]["layers"]):
            print(f"    R layer {layers[li]:2d}: " + "  ".join(f"{b} {L[b]['mean']:+.4f}±{L[b]['sem']:.4f}" for b, _, _ in BINS))


# ----------------------------------------------------------------------------- probes
@torch.no_grad()
def features(model, X, C, frames_per_clip, dev, batch=8):
    """frames_per_clip: list (per clip) of frame indices. Returns (S, n_R_layers, R*D) register features."""
    cap = {}
    hooks = [blk.register_forward_hook(lambda m, args, out, i=i: cap.__setitem__(i, out))
             for i, blk in enumerate(model.blocks) if blk.kind == "R"]
    out = []
    try:
        for b0 in range(0, len(X), batch):
            x, c = X[b0:b0 + batch].to(dev), C[b0:b0 + batch].to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                model(x, torch.zeros(x.shape[:2], device=dev), c)
            reg = torch.stack([cap[i].float() for i in sorted(cap)], 2)                    # (B, T, layers, R, D)
            for j in range(len(x)):
                fr = frames_per_clip[b0 + j]
                if len(fr):
                    out.append(reg[j, fr].flatten(2).cpu())                                 # (F, layers, R*D)
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out)


def auc(score, y):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def ridge_auc(Xtr, ytr, gtr, Xte, yte, lams=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Ridge regression on +-1 labels; lambda (relative to n) chosen by AUC on a clip-wise 80/20 split of the
    training set; returns test AUC of the refit probe."""
    Xtr, Xte = Xtr.double(), Xte.double()
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    y = torch.as_tensor(2.0 * ytr - 1, dtype=torch.float64, device=Xtr.device)

    def fit(Xa, ya, lam):
        xm, ym = Xa.mean(0), ya.mean()
        Xc = Xa - xm
        w = torch.linalg.solve(Xc.T @ Xc + lam * len(Xa) * torch.eye(Xa.shape[1], dtype=Xa.dtype, device=Xa.device),
                               Xc.T @ (ya - ym))
        return lambda Z: ((Z - xm) @ w + ym).cpu().numpy()

    groups = np.unique(gtr)
    val_g = np.random.default_rng(0).choice(groups, max(1, len(groups) // 5), replace=False)
    v = torch.as_tensor(np.isin(gtr, val_g), device=Xtr.device)
    scores = [auc(fit(Xtr[~v], y[~v], lam)(Xtr[v]), ytr[v.cpu().numpy()]) for lam in lams]
    lam = lams[int(np.argmax(scores))]
    return dict(auc=auc(fit(Xtr, y, lam)(Xte), yte), lam=lam, auc_val=max(scores))


def probe_sets(model, root, n, ms, seed, dev, max_neg):
    X, C, gap = load_clips(root, n, 128, ms, seed)
    N, T = gap.shape
    th = torch.nn.functional.adaptive_avg_pool2d(X.flatten(0, 1).float(), 8).reshape(N, T, -1)  # (N, T, 192)
    rng = np.random.default_rng(seed)
    # lag probes
    fr_lag = [list(PROBE_T)] * N
    F_lag = features(model, X, C, fr_lag, dev)
    tg = {}
    for k in LAGS:
        tg[f"thumb_{k}"] = torch.cat([th[i, [t - k for t in PROBE_T]] for i in range(N)])
        tg[f"pose_{k}"] = torch.cat([torch.stack([relative_pose(C[i:i + 1].float(), t, k)[0] for t in PROBE_T]) for i in range(N)])
    inp = torch.cat([th, C.float()], -1)
    B_lag = torch.cat([inp[i, list(PROBE_T)] for i in range(N)])
    g_lag = np.repeat(np.arange(N), len(PROBE_T))
    # revisit probe: all far revisits at t >= 65, plus up to max_neg first visits per clip
    fr_rev, lab = [], []
    for i in range(N):
        pos = np.nonzero((gap[i] >= 64) & (np.arange(T) >= 65))[0]
        neg = np.nonzero((gap[i] == -1) & (np.arange(T) >= 65))[0]
        neg = rng.choice(neg, min(len(neg), max_neg), replace=False) if len(neg) else neg
        fr = sorted(set(pos.tolist()) | set(neg.tolist()))
        fr_rev.append(fr)
        lab += [int(gap[i, t] >= 64) for t in fr]
    F_rev = features(model, X, C, fr_rev, dev)
    B_rev = torch.cat([torch.cat([inp[i, fr], torch.tensor(fr, dtype=torch.float32)[:, None] / T], -1)
                       for i, fr in enumerate(fr_rev) if len(fr)])
    g_rev = np.concatenate([np.full(len(fr), i) for i, fr in enumerate(fr_rev)])
    return dict(F_lag=F_lag, tg=tg, B_lag=B_lag, g_lag=g_lag, F_rev=F_rev, B_rev=B_rev, y_rev=np.array(lab), g_rev=g_rev)


def probes(model, a, dev, ms):
    t0 = time.time()
    tr = probe_sets(model, Path(a.data) / "train", a.probe_train, ms, 0, dev, a.max_neg)
    te = probe_sets(model, Path(a.data) / "eval", a.probe_test, ms, 1, dev, a.max_neg)
    print(f"[probes] lag samples {len(tr['g_lag'])} / {len(te['B_lag'])}; revisit samples {len(tr['y_rev'])} "
          f"({tr['y_rev'].sum()} positive) / {len(te['y_rev'])} ({te['y_rev'].sum()} positive) ({time.time() - t0:.0f} s)", flush=True)
    on = lambda z: z.to(dev)
    n_layers = tr["F_lag"].shape[1]
    res = dict(lags=LAGS, probe_t=PROBE_T, r_layers=[i for i, b in enumerate(model.blocks) if b.kind == "R"],
               lag=[], revisit=[])
    for name, ytr in tr["tg"].items():
        yte = on(te["tg"][name])
        r = ridge_r2(on(tr["B_lag"]), on(ytr), tr["g_lag"], on(te["B_lag"]), yte)
        res["lag"].append(dict(target=name, features="input", layer=None, **r))
        for li in range(n_layers):
            r = ridge_r2(on(tr["F_lag"][:, li]), on(ytr), tr["g_lag"], on(te["F_lag"][:, li]), yte)
            res["lag"].append(dict(target=name, features="reg", layer=li, **r))
    print(f"[probes] lag probes done ({time.time() - t0:.0f} s)", flush=True)
    r = ridge_auc(on(tr["B_rev"]), tr["y_rev"], tr["g_rev"], on(te["B_rev"]), te["y_rev"])
    res["revisit"].append(dict(features="input+t", layer=None, **r))
    for li in range(n_layers):
        r = ridge_auc(on(tr["F_rev"][:, li]), tr["y_rev"], tr["g_rev"], on(te["F_rev"][:, li]), te["y_rev"])
        res["revisit"].append(dict(features="reg", layer=li, **r))
    res["n"] = dict(lag_train=len(tr["g_lag"]), lag_test=len(te["B_lag"]), rev_train=len(tr["y_rev"]),
                    rev_train_pos=int(tr["y_rev"].sum()), rev_test=len(te["y_rev"]), rev_test_pos=int(te["y_rev"].sum()))
    json.dump(res, open(a.out / "probes.json", "w"), indent=1)
    print(f"[probes] done ({time.time() - t0:.0f} s). Test R^2, input / best register layer:")
    for name in tr["tg"]:
        rr = [x for x in res["lag"] if x["target"] == name]
        best = max((x for x in rr if x["features"] == "reg"), key=lambda x: x["r2"])
        print(f"  {name:9s} input {rr[0]['r2']:.3f}  reg {best['r2']:.3f} (R layer #{best['layer']})")
    best = max(res["revisit"][1:], key=lambda x: x["auc"])
    print(f"  revisit AUC: input+t {res['revisit'][0]['auc']:.3f}  reg best {best['auc']:.3f} (R layer #{best['layer']}); "
          "per layer " + " ".join(f"{x['auc']:.3f}" for x in res["revisit"][1:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--data", required=True, help="the prepared/ folder with train/ and eval/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-weights", action="store_true")
    ap.add_argument("--what", default="attention,probes")
    ap.add_argument("--clips", type=int, default=256, help="held-out clips for the attention statistics")
    ap.add_argument("--attn-per-clip", type=int, default=4)
    ap.add_argument("--probe-train", type=int, default=512)
    ap.add_argument("--probe-test", type=int, default=256)
    ap.add_argument("--max-neg", type=int, default=8, help="first-visit frames per clip for the revisit probe")
    a = ap.parse_args()
    a.out = Path(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(a, dev)
    ms = ck["config"]["data"].get("maze_size", 9.0)
    json.dump(dict(ckpt=a.ckpt, step=ck["step"], weights="raw" if a.raw_weights else "ema",
                   register_memory=ck["config"]["model"].get("register_memory"), pattern=ck["config"]["model"]["pattern"]),
              open(a.out / "meta.json", "w"), indent=1)
    if "attention" in a.what:
        attention(model, a, dev, ms)
    if "probes" in a.what:
        probes(model, a, dev, ms)


if __name__ == "__main__":
    main()
