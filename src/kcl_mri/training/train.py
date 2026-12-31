"""Train from the code/ directory with PYTHONPATH=src. See --help for stages."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from kcl_mri.models import UNet, PatchGAN
from kcl_mri.training.losses import PerceptualLoss, StructuralLoss


SEED, BATCH = 42, 4
STAGES = ("W", "A", "B", "C", "D", "T2")
RUNS, CACHE = Path("artifacts/runs"), Path("artifacts/cache")
SPLIT = Path("splits/kcl_v1.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"


def seed_all(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def save(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def publish(source, path):
    """Keep one copy on disk when an immutable snapshot serves several roles."""
    if path.exists() and path.samefile(source):
        return
    temp = path.with_suffix(".link.tmp")
    temp.unlink(missing_ok=True)
    try:
        os.link(source, temp)
    except OSError:
        shutil.copyfile(source, temp)
    temp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def get_split():
    split = json.loads(SPLIT.read_text(encoding="utf-8-sig"))
    groups = [split[k] for k in ("train", "val", "test")]
    if [len(g) for g in groups] != [16, 3, 4] or len(set(sum(groups, []))) != 23:
        raise ValueError("Expected a disjoint KCL 16/3/4 split")
    return split


def read_subject(seq, sid):
    file = CACHE / seq / f"{sid}.npz"
    with np.load(file, allow_pickle=False) as data:
        batch = np.stack([data[k] for k in ("x", "y", "mask")], axis=1).astype(np.float32)
    if (batch.ndim != 4 or not len(batch) or batch.shape[1:] != (3, 256, 256)
            or not np.isfinite(batch).all() or batch.min() < -1e-5 or batch.max() > 1.00001):
        raise ValueError(f"Invalid cache file {file}, expected finite [0,1] x,y,mask")
    return batch


def train_cache(seq, ids):
    # Fit the small 2D dataset in device memory; avoid per-step decompression and I/O.
    data = np.concatenate([read_subject(seq, sid) for sid in ids])
    return torch.from_numpy(data).to(DEVICE)


def batches(data, epoch, stage):
    # Explicit generator keeps the sample order and transforms independent of networks.
    offset = 0 if stage == "W" else 100 if stage == "T2" else 10
    stream = torch.Generator(device=DEVICE).manual_seed(SEED + offset + epoch)
    perm = torch.randperm(len(data), generator=stream, device=DEVICE)
    for ids in perm.split(BATCH):
        rows = data[ids]
        rnd = 2 * torch.rand(len(rows), 4, device=DEVICE, generator=stream) - 1
        angle = rnd[:, 0] * (5 * np.pi / 180)
        inv = 1 / (1 + 0.03 * rnd[:, 1])
        c, s = inv * angle.cos(), inv * angle.sin()
        dx, dy = rnd[:, 2] / 32, rnd[:, 3] / 32
        transform = torch.stack((c, -s, dx, s, c, dy), dim=1).view(-1, 2, 3)
        grid = F.affine_grid(transform, rows.shape, align_corners=False)
        images = F.grid_sample(rows[:, :2], grid, align_corners=False)
        mask = F.grid_sample(rows[:, 2:], grid, mode="nearest", align_corners=False)
        yield images[:, :1], images[:, 1:2], mask


def adam(net, lr):
    opts = dict(lr=lr, betas=(0.5, 0.999))
    if AMP and "fused" in torch.optim.Adam.__init__.__code__.co_varnames:
        opts["fused"] = True
    return torch.optim.Adam(net.parameters(), **opts)


def network(model):
    return model.to(DEVICE, memory_format=torch.channels_last)


class Engine:
    def __init__(self, stage, lr):
        self.gen = network(UNet())
        self.disc = network(PatchGAN()) if stage in ("B", "C") else None
        self.perc = network(PerceptualLoss()) if stage == "C" else None
        self.struct = StructuralLoss().to(DEVICE) if stage == "D" else None
        self.opt = adam(self.gen, lr)
        self.dopt = adam(self.disc, 2e-4) if self.disc is not None else None
        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=AMP, init_scale=128)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=AMP, init_scale=128)

    def step(self, x, y, mask):
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, enabled=AMP):
            pred = self.gen(x)
        zero = x.new_zeros(())
        adv = perc = struct = disc = zero
        if self.disc is not None:
            self.disc.requires_grad_(True)
            self.dopt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=AMP):
                real = self.disc(x, y)
                fake = self.disc(x, pred.detach())
                disc = 0.5 * (F.binary_cross_entropy_with_logits(real, torch.ones_like(real)) +
                              F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake)))
            self.scaler.scale(disc).backward()
            self.scaler.step(self.dopt)
            self.disc.requires_grad_(False)
        with torch.autocast(device_type=DEVICE.type, enabled=AMP):
            l1 = F.l1_loss(pred, y)
            if self.disc is not None:
                logits = self.disc(x, pred)
                adv = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
            if self.perc is not None:
                perc = self.perc(pred, y)
        if self.struct is not None:
            struct = self.struct(pred, y, mask)
        loss = 100 * l1 + adv + 10 * perc + 10 * struct
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        return torch.stack([v.detach() for v in (loss, l1, adv, perc, struct, disc)])

    def state(self):
        state = {"optimizer": self.opt.state_dict(), "scaler": self.scaler.state_dict()}
        if self.disc is not None:
            state.update(discriminator=self.disc.state_dict(), d_optimizer=self.dopt.state_dict())
        return state

    def restore(self, checkpoint):
        self.gen.load_state_dict(checkpoint["model"])
        self.opt.load_state_dict(checkpoint["optimizer"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        if self.disc is not None:
            self.disc.load_state_dict(checkpoint["discriminator"])
            self.dopt.load_state_dict(checkpoint["d_optimizer"])


@torch.inference_mode()
def validate(model, subjects):
    from kcl_mri.metrics import subject_metrics
    model.eval()
    scores = {}
    for sid, data in subjects.items():
        x = torch.from_numpy(data[:, :1]).to(DEVICE)
        pred = torch.cat([model(t) for t in x.split(BATCH)]).cpu().numpy()[:, 0]
        if not np.isfinite(pred).all() or pred.std() < 1e-6:
            raise FloatingPointError(f"Invalid or collapsed predictions on {sid}")
        result = subject_metrics(pred, data[:, 1], data[:, 2].astype(bool))
        scores[sid] = {k: float(result[k]) for k in ("ssim", "mae", "psnr")}
    model.train()
    means = {k: float(np.mean([v[k] for v in scores.values()])) for k in ("ssim", "mae", "psnr")}
    if not np.isfinite(list(means.values())).all():
        raise FloatingPointError("Invalid validation metrics")
    return means, scores


def should_extend(history, epoch):
    recent = [r["ssim"] for r in history if r["epoch"] > epoch - 4 and "ssim" in r]
    past = [r["ssim"] for r in history if r["epoch"] <= epoch - 4 and "ssim" in r]
    return max(recent) - max(past) >= 0.001


def select_best(history):
    vals = [r for r in history if "ssim" in r]
    threshold = max(r["ssim"] for r in vals) - 0.001
    return min((r for r in vals if r["ssim"] >= threshold),
               key=lambda r: (r["mae"], -r["psnr"], r["epoch"]))


def write_history(path, rows):
    fields = "epoch steps samples seconds peak_mib loss l1 adv perc struct disc ssim mae psnr".split()
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def smoke(split):
    import io
    seed_all(SEED)
    data = train_cache("T1", split["train"][:2])
    data = data[torch.linspace(0, len(data)-1, 10, device=DEVICE).long()[1:-1]]
    engine = Engine("W", 2e-4)
    param = next(engine.gen.parameters())
    original = param.detach().clone()
    losses = []
    for i in range(40):
        batch = data[4 * (i % 2):4 * (i % 2 + 1)]
        losses.append(float(engine.step(*batch.split(1, dim=1))[0]))
    if (not np.isfinite(losses).all() or torch.equal(original, param)
            or not param.grad.abs().sum().item() > 0 or np.mean(losses[-4:]) >= np.mean(losses[:4])):
        raise RuntimeError("Check training gradients and loss progression")
    engine.gen.eval()
    buffer = io.BytesIO()
    torch.save(engine.gen.state_dict(), buffer)
    buffer.seek(0)
    reloaded = network(UNet()).eval()
    reloaded.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
    with torch.no_grad():
        x = data[:BATCH, :1]
        torch.testing.assert_close(reloaded(x), engine.gen(x))
    print(f"Smoke passed: first/last four losses {np.mean(losses[:4]):.4f} -> "
          f"{np.mean(losses[-4:]):.4f}. Reload OK. No weights retained.", flush=True)


def run(stage, split, resume, *, fixed_epochs=None, random_init=False):
    if random_init and stage != "T2":
        raise ValueError("Random initialization control is for T2 only")
    if fixed_epochs is not None and (fixed_epochs < 2 or fixed_epochs % 2):
        raise ValueError("Validation requires an even epoch budget")
    seed_all(SEED)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    if AMP:
        torch.cuda.empty_cache()
    seq = "T2" if stage == "T2" else "T1"
    lr = {"W": 2e-4, "T2": 5e-5}.get(stage, 1e-4)
    target = {"W": 10, "T2": 8}.get(stage, 12)
    cap = {"W": 10, "T2": 10}.get(stage, 20)
    out = RUNS / stage
    last = out / "last.pth"
    parent = None if stage == "W" else RUNS / ("A/best.pth" if stage == "T2" else "W/last.pth")
    if fixed_epochs is not None:
        target = cap = fixed_epochs
    if random_init:
        parent = None
        out = RUNS / "T2_random"
        last = out / "last.pth"
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError(f"Existing {out}. Pass --resume to recover or skip completed runs.")
    print(f"Loading {stage}, device {DEVICE}", flush=True)
    config = dict(stage=stage, seq=seq, lr=lr, batch=BATCH, seed=SEED, minimum=target, cap=cap,
                  amp=AMP, torch=str(torch.__version__), split_sha256=digest(SPLIT),
                  cache_sha256={s: digest(CACHE / seq / f"{s}.npz")
                                for s in split["train"] + split["val"]},
                  parent_sha256=digest(parent) if parent else None,
                  losses={"l1": 100, "adv": int(stage in ("B", "C")),
                          "perc": 10 if stage == "C" else 0, "struct": 10 if stage == "D" else 0})
    cfg = out / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError(f"Run {stage} has different data, parent or configuration")
    if last.is_file() and (out / "complete.json").exists():
        print(f"{stage}: already complete", flush=True)
        return
    engine = Engine(stage, lr)
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps(config, indent=2))
    if last.is_file():
        ck = load(last)
        engine.restore(ck)
        rows, target = ck["history"], ck["target"]
        del ck
        publish(out / f"candidate_{select_best(rows)['epoch']}.pth", out / "best.pth")
        print(f"Resuming {stage} after epoch {len(rows)}", flush=True)
    elif parent:
        ck = load(parent)
        if stage != "T2" and ck["epoch"] != 10:
            raise RuntimeError("The common warm-up has not reached epoch 10")
        if not (parent.parent / "complete.json").is_file():
            raise RuntimeError("Finish prior stage before branching")
        engine.gen.load_state_dict(ck["model"])
        del ck
    data = train_cache(seq, split["train"])
    val = {sid: read_subject(seq, sid) for sid in split["val"]}
    while len(rows) < target:
        epoch = len(rows) + 1
        seed_all(1000 + epoch)
        if AMP:
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        total = torch.zeros(6, device=DEVICE)
        for step, (x, y, mask) in enumerate(batches(data, epoch, stage), 1):
            total += engine.step(x, y, mask) * x.shape[0]
        losses = (total / len(data)).tolist()
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"Nonfinite loss in {stage} at {epoch}")
        row = {"epoch": epoch, "steps": step, "samples": len(data),
               **dict(zip("loss l1 adv perc struct disc".split(), losses))}
        if epoch % 2 == 0:
            means, by_subject = validate(engine.gen, val)
            row.update(means)
            (out / f"val_{epoch:02d}.json").write_text(json.dumps(by_subject, indent=2))
        row["seconds"] = round(time.perf_counter() - t, 3)
        row["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20, 1) if AMP else 0
        rows.append(row)
        write_history(out / "history.csv", rows)
        if epoch % 2 == 0:
            if epoch == target and target < cap and should_extend(rows, epoch):
                target = min(target + 4, cap)
            snapshot = {"epoch": epoch, "model": engine.gen.state_dict(), "stage": stage,
                        "metrics": means}
            # Keep only contenders in the 0.001 SSIM band. This also covers
            # a former runner-up becoming best after the eligibility cutoff rises.
            best_epoch = select_best(rows)["epoch"]
            cutoff = max(r["ssim"] for r in rows if "ssim" in r) - 0.001
            candidate = out / f"candidate_{epoch}.pth"
            if means["ssim"] >= cutoff or epoch == 12 or (fixed_epochs and epoch == target):
                save(snapshot, candidate)
            if fixed_epochs and epoch == target:
                publish(candidate, out / "final.pth")
            if epoch == 12:
                publish(candidate, out / "epoch12.pth")
            publish(out / f"candidate_{best_epoch}.pth", out / "best.pth")
            if epoch % 4 == 0 or epoch == target:
                save({**snapshot, **engine.state(), "history": rows, "target": target}, last)
                # Wait until the durable restart point no longer needs earlier contenders.
                for r in rows:
                    p = out / f"candidate_{r['epoch']}.pth"
                    if p.is_file() and r.get("ssim", -2) < cutoff:
                        p.unlink()
        print(f"{stage} epoch {epoch}/{target} " + json.dumps(row), flush=True)
    summary = dict(best=select_best(rows), epochs=len(rows), steps=sum(r["steps"] for r in rows),
                   started_utc=started_utc, session_seconds=round(time.perf_counter() - started, 3),
                   finished_utc=datetime.now(timezone.utc).isoformat())
    (out / "complete.json").write_text(json.dumps(summary, indent=2))
    for r in rows:
        (out / f"candidate_{r['epoch']}.pth").unlink(missing_ok=True)
    print(f"{stage} completed: {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", nargs="+", choices=("smoke", "all", *STAGES), required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Recover from the last 4-epoch or final checkpoint, skip finished stages")
    args = parser.parse_args()
    if "all" in args.stage and len(args.stage) != 1:
        parser.error("Use --stage all alone")
    torch.set_num_threads(3)
    split = get_split()
    for stage in STAGES if args.stage == ["all"] else args.stage:
        if stage == "smoke":
            smoke(split)
        else:
            run(stage, split, args.resume)


if __name__ == "__main__":
    main()
