"""Run from repository root with PYTHONPATH=src."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from kcl_mri.training import train as t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "train", "evaluate"])
    args = parser.parse_args()
    root = Path("artifacts/t2_pair")
    t.RUNS = Path(os.environ.get("T2_PAIR_RUNS", root / "runs"))
    t.CACHE = root / "cache"
    split = t.get_split()
    for seq in ("T1", "T2"):
        for group in ("train", "val", "test"):
            count = sum(len(t.read_subject(seq, sid)) for sid in split[group])
            print(seq, group, count, flush=True)
    if args.action == "check":
        return
    torch.set_num_threads(3)
    if args.action == "train":
        if not t.AMP:
            raise RuntimeError("CUDA required for the full training run")
        for stage, epochs in [("W", 10), ("A", 20), ("T2", 100)]:
            t.run(stage, split, True, fixed_epochs=epochs)
        t.run("T2", split, True, fixed_epochs=100, random_init=True)
        return

    scores = {}
    for arm in ("T2", "T2_random"):
        folder = t.RUNS / arm
        summary = json.loads((folder / "complete.json").read_text())
        ck = t.load(folder / "final.pth")
        if ck["epoch"] != 100 or summary["epochs"] != 100:
            raise ValueError("Both arms must finish epoch 100")
        model = t.network(t.UNet())
        model.load_state_dict(ck["model"])
        subjects = {sid: t.read_subject("T2", sid) for sid in split["test"]}
        _, scores[arm] = t.validate(model, subjects)
    scores["transfer_minus_random"] = {
        sid: {k: scores["T2"][sid][k] - scores["T2_random"][sid][k]
              for k in ("ssim", "mae", "psnr")} for sid in split["test"]}
    scores["mean_difference"] = {
        k: float(np.mean([row[k] for row in scores["transfer_minus_random"].values()]))
        for k in ("ssim", "mae", "psnr")}
    result = json.dumps(scores, indent=2)
    print(result)
    with (root / "paired_test.json").open("x") as f:
        f.write(result)


if __name__ == "__main__":
    main()
