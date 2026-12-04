"""Training loop (single GPU).

  python -m regdit.train configs/stage1.yaml [key=value ...]
Writes runs/<name>/{config.yaml, log.jsonl, last.pt}. `init_from` loads model + EMA weights from another run's
checkpoint with a fresh optimizer (stage 3 fine-tunes); `resume` continues this run from runs/<name>/last.pt
(reseeded, log records after the checkpoint dropped, a "resumed" event logged). `train.decay_start` adds a linear
learning-rate decay to 0 at `train.steps` (warmup-stable-decay). `train.lr_points` ([[step, lr], ...]) replaces that
schedule with a piecewise-linear one, e.g. re-warming a decayed run: [[70000, 0], [72000, 3e-4], [120000, 3e-4],
[140000, 0]]. `train.early_stop` ({start, patience, metric}) stops when the validation loss has not improved on its best
since step `start` for `patience` validations in a row. `metric` picks the loss: "ema" (default; EMA weights), "raw", or
"either" (stop only when neither the raw nor the EMA loss has improved on its own best: at a high constant learning
rate the EMA of weights can get worse while the raw weights still improve).
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .data import MemoryMazeClips
from .diffusion import DiffusionConfig, fixed_level_vmse, training_loss
from .model import DiTConfig, VideoDiT, count_params


def pick_device(name=None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str, overrides=()) -> dict:
    cfg = yaml.safe_load(open(path))
    for o in overrides:
        k, v = o.split("=", 1)
        d = cfg
        *ks, last = k.split(".")
        for kk in ks:
            d = d.setdefault(kk, {})
        d[last] = yaml.safe_load(v)
    return cfg


def build_model(cfg: dict) -> VideoDiT:
    return VideoDiT(DiTConfig(**cfg["model"]))


class EMA:
    """Exponential moving average of the weights. With warmup, the decay is min(decay, (1 + step) / (10 + step)), so
    early in training the average covers roughly the steps so far instead of the untrained start."""

    def __init__(self, model, decay, warmup: bool = True):
        self.decay, self.warmup = decay, warmup
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step: int = 10 ** 9):
        d = min(self.decay, (1 + step) / (10 + step)) if self.warmup else self.decay
        for e, p in zip(self.shadow.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1 - d)


def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and n not in ("registers",) else no_decay).append(p)
    return [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.0)]


VAL_LEVELS = (0.2, 0.5, 0.8)


@torch.no_grad()
def val_metrics(model, batches, dcfg, device, amp) -> dict:
    """Deterministic validation: the training objective (fixed noise draws) and, with the first half of each clip
    clean, the v-MSE of the remaining frames at fixed noise levels (low / mid / high)."""
    was_training = model.training
    model.eval()
    out = {"loss": 0.0, **{f"vmse_u{u}": 0.0 for u in VAL_LEVELS}}
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(1234)
        for bi, b in enumerate(batches):
            x, c = b["frames"].to(device), b["cond"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out["loss"] += training_loss(model, x, c, DiffusionConfig(**{**dcfg.__dict__, "cond_dropout": 0.0}))[
                    "loss"].item()
                for u in VAL_LEVELS:
                    out[f"vmse_u{u}"] += fixed_level_vmse(model, x, c, u, x.shape[1] // 2, seed=bi).mean().item()
    model.train(was_training)
    return {k: v / max(len(batches), 1) for k, v in out.items()}


def run_info(cfg, model, device) -> dict:
    """Environment and model facts saved once per run (run_info.json)."""
    import os
    import platform
    import subprocess
    info = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(), python=platform.python_version(),
                torch=torch.__version__, device=str(device),
                params=count_params(model), pattern=model.cfg.pattern,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    try:
        root = Path(__file__).resolve().parents[1]
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                                     stderr=subprocess.DEVNULL).strip()
        info["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True))
    except Exception:
        info["git_commit"] = None
    from .flops import flops_per_frame
    info["flops_per_frame"] = flops_per_frame(model.cfg, cfg["data"]["clip_len"])
    return info


def quick_eval(ckpt: Path, cfg: dict, device) -> None:
    """Small generation check on a just-saved checkpoint (rollout, teacher-forced, copy baselines), so that sample
    quality can be followed during training. Never stops training on failure."""
    qe = cfg["train"].get("quick_eval", {})
    if not qe or not qe.get("enabled", True):
        return
    try:
        from . import evaluate
        evaluate.main([str(ckpt), "--data", cfg["data"]["val"], "--clips", str(qe.get("clips", 16)),
                       "--context", "8", "--new", str(qe.get("new", 8)), "--steps", str(qe.get("steps", 25)),
                       "--batch", str(qe.get("clips", 16)), "--save-videos", "4", "--tag", "quick",
                       "--device", str(device)])
    except Exception as e:  # pragma: no cover
        print(f"[train] quick eval failed (training continues): {e!r}", flush=True)


BINS = {"lo": (0.0, 1 / 3), "mid": (1 / 3, 2 / 3), "hi": (2 / 3, 1.01)}   # noise level u of the frame


def new_window() -> dict:
    return dict(losses=[], vmses=[], gnorms=[], cur_loss=0.0, cur_vmse=0.0, data_s=0.0,
                bin_sum={k: 0.0 for k in BINS}, bin_n={k: 0 for k in BINS})


def bin_errors(acc, out):
    """Accumulate per-frame v-MSE of trained (noised) frames by noise level: low / mid / high noise."""
    err, u, m = out["frame_err"], out["frame_u"], out["frame_mask"] > 0
    for k, (lo, hi) in BINS.items():
        sel = m & (u >= lo) & (u < hi)
        acc["bin_sum"][k] += float(err[sel].sum())
        acc["bin_n"][k] += int(sel.sum())


def fmt_train(name, r, total, eta_s) -> str:
    mem = f" | mem {r['peak_mem_gb']:.1f}G" if "peak_mem_gb" in r else ""
    return (f"[{name}] step {r['step']}/{total} ({100 * r['step'] / total:.1f}%) | loss {r['loss']:.5f} "
            f"±{r['loss_std']:.5f} [{r['loss_min']:.5f}, {r['loss_max']:.5f}] smooth {r['loss_smooth']:.5f} | "
            f"v-mse lo/mid/hi noise {r['v_mse_lo']:.3f}/{r['v_mse_mid']:.3f}/{r['v_mse_hi']:.3f} | "
            f"gnorm {r['grad_norm']:.3f} (max {r['grad_norm_max']:.3f}) | lr {r['lr']:.1e} | "
            f"{r['sec_per_step']:.2f}s/it {r['tokens_per_s'] / 1e3:.1f}k tok/s data {100 * r['data_frac']:.0f}%"
            f"{mem} | ETA {eta_s / 3600:.1f}h")


def fmt_val(name, r) -> str:
    v = lambda p: "/".join(f"{r[f'{p}vmse_u{u}']:.3f}" for u in VAL_LEVELS)
    return (f"[{name}] VAL step {r['step']} | loss {r['val_loss']:.5f} (EMA {r['val_ema_loss']:.5f}) | "
            f"v-mse given clean half, noise {'/'.join(str(u) for u in VAL_LEVELS)}: {v('val_')} "
            f"(EMA {v('val_ema_')}) | {r['val_seconds']:.0f}s")



def lr_schedule(s: int, tc: dict) -> float:
    """Linear warmup over `warmup` steps, then constant; with `decay_start`, linear decay to 0 at `steps`
    (warmup-stable-decay). With `lr_points`, piecewise-linear through those (step, lr) points, constant outside."""
    pts = tc.get("lr_points")
    if pts:
        pts = sorted((int(a), float(b)) for a, b in pts)
        if s <= pts[0][0]:
            return pts[0][1]
        for (s0, l0), (s1, l1) in zip(pts, pts[1:]):
            if s <= s1:
                return l0 + (l1 - l0) * (s - s0) / max(s1 - s0, 1)
        return pts[-1][1]
    lr = tc["lr"] * min(1.0, (s + 1) / max(tc["warmup"], 1))
    d0 = tc.get("decay_start")
    if d0 is not None and s >= d0:
        lr *= max(0.0, 1.0 - (s - d0) / max(tc["steps"] - d0, 1))
    return lr


def clean_log_for_resume(run: Path, step: int):
    """Drop log records written after the checkpoint we resume from (a crash after the last checkpoint would
    otherwise leave duplicate steps). The original log is kept as log.jsonl.bak_<step> when anything is dropped."""
    p = run / "log.jsonl"
    if not p.exists():
        return
    lines = p.read_text().splitlines()
    keep = [l for l in lines if l.strip() and json.loads(l).get("step", 0) <= step]
    if len(keep) != len([l for l in lines if l.strip()]):
        shutil.copy(p, run / f"log.jsonl.bak_{step}")
        p.write_text("".join(l + "\n" for l in keep))
        print(f"[train] log: dropped {len(lines) - len(keep)} records after step {step}")


def save_ckpt(path, model, ema, opt, step, cfg, with_opt=True):
    d = dict(model=model.state_dict(), ema=ema.shadow.state_dict(), step=step, config=cfg)
    if with_opt:
        d["opt"] = opt.state_dict()
    tmp = Path(str(path) + ".tmp")
    torch.save(d, tmp)
    tmp.replace(path)                       # atomic: a preempted job never leaves a half-written checkpoint


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    tc, dc = cfg["train"], cfg["data"]
    run = Path(cfg.get("run_dir", "runs")) / cfg["name"]
    (run / "ckpts").mkdir(parents=True, exist_ok=True)
    device = pick_device(tc.get("device"))
    amp = device.type == "cuda" and tc.get("bf16", True)
    torch.manual_seed(tc.get("seed", 0))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = build_model(cfg).to(device)
    ema = EMA(model, tc["ema"], warmup=tc.get("ema_warmup", True))
    dcfg = DiffusionConfig(**cfg.get("diffusion", {}))
    opt = torch.optim.AdamW(param_groups(model, tc["weight_decay"]), lr=tc["lr"], betas=tuple(tc["betas"]))
    step, resumed = 0, False
    if cfg.get("init_from") and not (tc.get("resume") and (run / "last.pt").exists()):
        ck = torch.load(cfg["init_from"], map_location="cpu")
        model.load_state_dict(ck["model"])
        ema.shadow.load_state_dict(ck["ema"])
        print(f"[train] initialised from {cfg['init_from']} (step {ck['step']})")
    if tc.get("resume") and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu")
        model.load_state_dict(ck["model"])
        ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        # Reseed, or the resumed segment would replay the clip order and noise draws of steps 0, 1, ...
        torch.manual_seed(tc.get("seed", 0) + step)
        print(f"[train] resumed at step {step}")
        resumed = True
        clean_log_for_resume(run, step)
        if (run / "config.yaml").exists():          # keep the config the run was trained with so far
            shutil.copy(run / "config.yaml", run / f"config_until_{step}.yaml")
    fwd = torch.compile(model) if tc.get("compile", False) else model     # same weights; compiled forward
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"), sort_keys=False)    # after loading: a mismatch fails first
    info = run_info(cfg, model, device)
    json.dump(info, open(run / f"run_info_{step}.json", "w"), indent=1)
    print(f"[train] {cfg['name']}: {info['params'] / 1e6:.2f}M params, pattern {info['pattern']}, device {device}, "
          f"bf16 {amp}, GFLOPs/frame {info['flops_per_frame'] / 1e9:.2f}")

    accum = tc.get("grad_accum", 1)
    micro = tc["batch"] // accum
    assert micro * accum == tc["batch"], "train.batch must be divisible by train.grad_accum"
    ds = MemoryMazeClips(dc["train"], clip_len=dc["clip_len"], frame_skip=dc["frame_skip"],
                         maze_size=dc.get("maze_size", 9.0), limit=dc.get("limit", 0))
    vs = MemoryMazeClips(dc["val"], clip_len=dc["clip_len"], frame_skip=dc["frame_skip"],
                         maze_size=dc.get("maze_size", 9.0), fixed=True, limit=dc.get("val_clips", 64))
    workers = dc.get("workers", 4)
    dl = DataLoader(ds, batch_size=micro, shuffle=True, num_workers=workers, drop_last=True,
                    persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    val_batches = list(DataLoader(vs, batch_size=min(micro, 16), shuffle=False))
    tokens_per_clip = dc["clip_len"] * (model.cfg.n_patches + model.cfg.registers)

    lr_at = lambda s: lr_schedule(s, tc)
    log = open(run / "log.jsonl", "a")
    it = iter(dl)
    acc = new_window()
    smooth, t0, t_run = None, time.time(), time.time()
    steps_at_start = step
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def write(rec, console=None):
        print(console or json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    if resumed:
        write(dict(step=step, event="resumed", steps=tc["steps"], lr=tc["lr"], decay_start=tc.get("decay_start"),
                   lr_points=tc.get("lr_points")))
    es = tc.get("early_stop") or {}
    es_on = es.get("metric", "ema")
    assert es_on in ("ema", "raw", "either"), es_on
    best, best_raw, stale = float("inf"), float("inf"), 0

    while step < tc["steps"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            td = time.time()
            try:
                b = next(it)
            except StopIteration:
                it = iter(dl)
                b = next(it)
            acc["data_s"] += time.time() - td
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = training_loss(fwd, b["frames"].to(device, non_blocking=True),
                                    b["cond"].to(device, non_blocking=True), dcfg)
            (out["loss"] / accum).backward()
            acc["cur_loss"] += out["loss"].item() / accum
            acc["cur_vmse"] += out["v_mse"].item() / accum
            bin_errors(acc, out)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        if not torch.isfinite(gn):
            write(dict(step=step, event="nonfinite_grad", grad_norm=float(gn)))
            if tc.get("stop_on_nan", True):
                raise RuntimeError(f"non-finite gradient at step {step}")
            continue
        opt.step()
        ema.update(model, step)
        step += 1
        acc["losses"].append(acc.pop("cur_loss"))
        acc["vmses"].append(acc.pop("cur_vmse"))
        acc["cur_loss"] = acc["cur_vmse"] = 0.0
        acc["gnorms"].append(float(gn))
        smooth = acc["losses"][-1] if smooth is None else 0.98 * smooth + 0.02 * acc["losses"][-1]
        if step % tc["log_every"] == 0 or step == 1:
            n, dt = len(acc["losses"]), time.time() - t0
            L = torch.tensor(acc["losses"])
            rec = dict(step=step, loss=L.mean().item(), loss_std=L.std().item() if n > 1 else 0.0,
                       loss_min=L.min().item(), loss_max=L.max().item(), loss_smooth=smooth,
                       v_mse=sum(acc["vmses"]) / n,
                       **{f"v_mse_{k}": acc["bin_sum"][k] / max(acc["bin_n"][k], 1) for k in BINS},
                       grad_norm=sum(acc["gnorms"]) / n, grad_norm_max=max(acc["gnorms"]),
                       lr=lr_at(step - 1), sec_per_step=dt / n, data_frac=acc["data_s"] / max(dt, 1e-9),
                       clips_per_s=n * tc["batch"] / dt, tokens_per_s=n * tc["batch"] * tokens_per_clip / dt,
                       elapsed_h=(time.time() - t_run) / 3600)
            if device.type == "cuda":
                rec["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            rate = (time.time() - t_run) / max(step - steps_at_start, 1)
            write(rec, console=fmt_train(cfg["name"], rec, tc["steps"], rate * (tc["steps"] - step)))
            acc = new_window()
            t0 = time.time()
        if step % tc["val_every"] == 0 or step == tc["steps"]:
            tv = time.time()
            rec = dict(step=step, **{f"val_{k}": v for k, v in val_metrics(model, val_batches, dcfg, device, amp).items()},
                       **{f"val_ema_{k}": v for k, v in val_metrics(ema.shadow, val_batches, dcfg, device, amp).items()})
            rec["val_seconds"] = time.time() - tv
            write(rec, console=fmt_val(cfg["name"], rec))
            t0 += time.time() - tv                 # keep validation time out of the throughput numbers
            if es and step >= es.get("start", 0):
                better_ema, better_raw = rec["val_ema_loss"] < best, rec["val_loss"] < best_raw
                best, best_raw = min(best, rec["val_ema_loss"]), min(best_raw, rec["val_loss"])
                improved = {"ema": better_ema, "raw": better_raw, "either": better_ema or better_raw}[es_on]
                stale = 0 if improved else stale + 1
                if stale >= es["patience"]:
                    save_ckpt(run / "last.pt", model, ema, opt, step, cfg)
                    write(dict(step=step, event="early_stop", metric=es_on, best_val_ema_loss=best, best_val_loss=best_raw,
                               patience=es["patience"]))
                    break
        if step % tc["ckpt_every"] == 0 or step == tc["steps"]:
            save_ckpt(run / "last.pt", model, ema, opt, step, cfg)
        if tc.get("keep_every") and step % tc["keep_every"] == 0:
            kept = run / "ckpts" / f"step{step:07d}.pt"
            save_ckpt(kept, model, ema, opt, step, cfg, with_opt=False)
            tq = time.time()
            quick_eval(kept, cfg, device)
            write(dict(step=step, event="quick_eval", seconds=time.time() - tq))
            t0 += time.time() - tq
    write(dict(step=step, event="done"))
    print(f"[train] done: {run}")


if __name__ == "__main__":
    main()
