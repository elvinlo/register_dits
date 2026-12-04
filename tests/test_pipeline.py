"""CPU dry run of the full pipeline: prepare -> train (tiny model) -> resume -> init_from -> evaluate."""
import json

import torch

from regdit import evaluate, train
from regdit.data import prepare
from regdit.diffusion import DiffusionConfig, sample_levels, training_loss
from regdit.model import DiTConfig, VideoDiT
from tests.test_data import fake_npz

TINY = ["model.dim=64", "model.heads=2", "model.registers=4", "model.window=4", "data.clip_len=12",
        "data.workers=0", "data.val_clips=4", "train.batch=4", "train.steps=6", "train.warmup=2",
        "train.log_every=2", "train.val_every=3", "train.ckpt_every=3", "train.bf16=false",
        "train.compile=false"]


def test_sample_levels_prefix():
    torch.manual_seed(0)
    u, mask = sample_levels(256, 10, 1.0, "cpu")
    pre = (u == 0)
    assert torch.all(pre.sum(1) >= 6) and torch.all(pre.sum(1) <= 9)       # prefix > half, < whole clip
    assert torch.equal(mask, (~pre).float())


def test_loss_decreases_on_one_batch():
    torch.manual_seed(0)
    m = VideoDiT(DiTConfig(img=32, dim=64, heads=2, registers=4, window=4, pattern="FXFR"))
    x = torch.rand(2, 6, 3, 32, 32) * 2 - 1
    c = torch.randn(2, 6, 4)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    d = DiffusionConfig(cond_dropout=0.0)
    first = None
    for i in range(150):
        torch.manual_seed(i % 4)                   # a few fixed noise draws
        loss = training_loss(m, x, c, d)["loss"]
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_pipeline(tmp_path):
    fake_npz(tmp_path / "raw_train", n=6, T=60)
    fake_npz(tmp_path / "raw_eval", n=4, T=60, seed=1)
    prepare(str(tmp_path / "raw_train"), str(tmp_path / "train"))
    prepare(str(tmp_path / "raw_eval"), str(tmp_path / "eval"))
    common = TINY + [f"data.train={tmp_path}/train", f"data.val={tmp_path}/eval", f"run_dir={tmp_path}/runs"]
    train.main(["configs/stage1.yaml"] + common + ["train.grad_accum=2", "train.keep_every=3",
                                                    "train.quick_eval={enabled: true, clips: 2, new: 2, steps: 2}"])
    assert (tmp_path / "runs" / "stage1_standard" / "eval" / "step0000006_quick.json").exists()
    assert (tmp_path / "runs" / "stage1_standard" / "ckpts" / "step0000006.pt").exists()
    train.main(["configs/stage2_r2.yaml"] + common)
    run2 = tmp_path / "runs" / "stage2_r2"
    log = [json.loads(l) for l in open(run2 / "log.jsonl")]
    assert any("val_ema_loss" in r and "val_vmse_u0.5" in r for r in log) and (run2 / "last.pt").exists()
    # resume continues from the checkpoint, here with a learning-rate decay over the added steps; a record written
    # after the checkpoint (as a crash would leave) is dropped, so every step appears once in the log
    with open(run2 / "log.jsonl", "a") as f:
        f.write(json.dumps(dict(step=7, loss=1.0)) + "\n")
    train.main(["configs/stage2_r2.yaml"] + common + ["train.resume=true", "train.steps=9", "train.decay_start=6",
                                                      "train.log_every=1"])
    assert torch.load(run2 / "last.pt", map_location="cpu")["step"] == 9
    log = [json.loads(l) for l in open(run2 / "log.jsonl")]
    steps = [r["step"] for r in log if "loss" in r and "val_loss" not in r]
    assert steps == sorted(set(steps)) and steps[-1] == 9
    assert [r["event"] for r in log if r.get("event") in ("done", "resumed")] == ["done", "resumed", "done"]
    lrs = [r["lr"] for r in log if "lr" in r and r["step"] > 6]
    assert lrs == sorted(lrs, reverse=True) and lrs[-1] < lrs[0]
    assert (run2 / "log.jsonl.bak_6").exists() and (run2 / "config_until_6.yaml").exists()
    # re-warm the decayed run and continue (piecewise-linear schedule); early stopping on a rising EMA val loss
    train.main(["configs/stage2_r2.yaml"] + common + ["train.resume=true", "train.steps=15", "train.log_every=1",
                                                      "train.val_every=1", "train.lr_points=[[9, 0], [11, 3.0e-4], [13, 3.0e-4], [15, 0]]",
                                                      "train.early_stop={start: 0, patience: 100}"])
    log = [json.loads(l) for l in open(run2 / "log.jsonl")]
    lr = {r["step"]: r["lr"] for r in log if "lr" in r and r["step"] > 9}
    assert lr[10] == 0.0 and lr[12] == lr[14] == 3.0e-4 and abs(lr[15] - 1.5e-4) < 1e-12   # logged lr = lr of the step just taken
    assert [r["event"] for r in log if r.get("event") in ("done", "resumed")] == ["done", "resumed", "done", "resumed", "done"]
    train.main(["configs/stage2_r2.yaml"] + common + ["train.resume=true", "train.steps=40", "train.val_every=1",
                                                      "train.lr_points=[[0, 0], [100, 0]]",   # lr 0 and a frozen EMA:
                                                      "train.ema=1.0", "train.ema_warmup=false",  # val loss flat
                                                      "train.early_stop={start: 0, patience: 1, metric: either}"])   # raw and EMA both flat
    log = [json.loads(l) for l in open(run2 / "log.jsonl")]
    stop = [r for r in log if r.get("event") == "early_stop"]
    assert len(stop) == 1 and stop[0]["metric"] == "either" and stop[0]["step"] == 17 and torch.load(run2 / "last.pt", map_location="cpu")["step"] == 17
    # stage 3a/3b initialise from stage 2 (same weights, wider register memory)
    for stage in ("stage3a", "stage3b"):
        train.main([f"configs/{stage}.yaml"] + common + [f"init_from={run2}/last.pt", "data.clip_len=24",
                                                          "train.steps=3"])
    ck = torch.load(tmp_path / "runs" / "stage3a_register_memory" / "last.pt", map_location="cpu")
    assert ck["config"]["model"]["register_memory"] == "all"
    evaluate.main([str(run2 / "last.pt"), "--clips", "4", "--context", "4", "--new", "3", "--steps", "2",
                   "--batch", "2"])
    out = json.load(open(run2 / "eval" / "step0000017.json"))
    assert len(out["psnr_per_frame"]) == 3 and (run2 / "eval" / "step0000017_samples.png").exists()
    assert len(out["tf_psnr_per_frame"]) == 3 and "copy_psnr_mean" in out and "copyprev_ssim_mean" in out
    assert (run2 / "eval" / "step0000017_perclip.npz").exists() and out["gflops_per_frame_step"] > 0


def test_lr_schedule():
    tc = dict(lr=1.0, warmup=10, steps=100)
    assert train.lr_schedule(0, tc) == 0.1 and train.lr_schedule(50, tc) == 1.0 and train.lr_schedule(99, tc) == 1.0
    tc["decay_start"] = 60
    assert train.lr_schedule(59, tc) == 1.0 and train.lr_schedule(60, tc) == 1.0
    assert abs(train.lr_schedule(80, tc) - 0.5) < 1e-9 and train.lr_schedule(100, tc) == 0.0
    tc["lr_points"] = [[100, 0.0], [110, 1.0], [150, 1.0], [170, 0.0]]       # re-warm a decayed run, decay again
    assert train.lr_schedule(100, tc) == 0.0 and abs(train.lr_schedule(105, tc) - 0.5) < 1e-9
    assert train.lr_schedule(130, tc) == 1.0 and abs(train.lr_schedule(160, tc) - 0.5) < 1e-9
    assert train.lr_schedule(170, tc) == 0.0 and train.lr_schedule(200, tc) == 0.0
