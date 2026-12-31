"""Controlled perturbations on 3 T references only. No training or inference."""
import csv
import hashlib
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "bupt-multisequence/data/bupt_40.csv"


def score(x, y, mask):
    # Complete 11x11 Gaussian windows; pairwise comparison on 7x7 interiors.
    valid = minimum_filter(mask, (1, 11, 11), mode="constant")
    safe = minimum_filter(mask, (1, 7, 7), mode="constant")
    pairs = safe[1:] & safe[:-1]
    assert valid.any() and pairs.any()

    def g(a):
        return gaussian_filter(a, (0, 1.5, 1.5), truncate=5 / 1.5)[valid]

    u, v = g(x), g(y)
    ssim = ((2*u*v + .0001) * (2*(g(x*y) - u*v) + .0009) /
            ((u*u + v*v + .0001) * (g(x*x) - u*u + g(y*y) - v*v + .0009)))
    dx, dy = np.diff(x, axis=0)[pairs], np.diff(y, axis=0)[pairs]
    return dict(ssim=ssim.mean(), ratio=np.abs(dx).mean()/np.abs(dy).mean(),
                diff_mae=np.abs(dx-dy).mean(), mae=np.abs(x-y)[mask].mean(),
                windows=int(valid.sum()), pair_pixels=int(pairs.sum()))


def mix(x, w):
    p = np.pad(x, ((1, 1), (0, 0), (0, 0)), mode="edge")
    return (1-w)*x + (w/2)*(p[:-2] + p[2:])


def run(root):
    with MANIFEST.open(encoding="utf-8-sig") as fp:
        files = [r for r in csv.DictReader(fp) if r["sequence"] == "GE"]
    assert len(files) == len({r["subject"] for r in files}) == 10
    rows = []
    for r in files:
        path = root / r["key"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Check git lfs and version for {path}")
        img = nib.as_closest_canonical(nib.load(path))
        dz = float(img.header.get_zooms()[2])
        z = np.rint(img.shape[2]//2 + np.arange(-7, 8)*9/dz).astype(int)
        assert z.min() >= 0 and z.max() < img.shape[2]
        stack = img.get_fdata()[:, :, z].transpose(2, 0, 1)
        y = np.clip(stack/np.percentile(stack, 99.5), 0, 1)
        mask = y > .1
        rng = np.random.default_rng(20261231 + int(r["subject"]))
        a, b = [np.clip(y+rng.normal(0, .05, y.shape), 0, 1) for _ in range(2)]
        avg = (a+b)/2
        for name, x in [("reference", y), ("noise_a", a), ("noise_b", b),
                        ("average", avg), ("average_z10", mix(avg, .1)),
                        ("average_z25", mix(avg, .25)), ("reference_z10", mix(y, .1)),
                        ("reference_z25", mix(y, .25))]:
            rows.append(dict(subject=r["subject"], condition=name, **score(x,y,mask)))
        print(r["subject"], "done", flush=True)
    with (HERE / "controls.csv").open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
