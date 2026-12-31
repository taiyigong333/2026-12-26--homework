"""Reproduce the paired decomposition and summarize the independent image controls."""
import csv
import math
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def keyed(rows, id_col, arm_col, fields):
    out = {}
    for row in rows:
        group = out.setdefault(row[id_col], {})
        arm = row[arm_col]
        assert arm not in group
        group[arm] = {k:float(row[k]) for k in fields}
        assert all(map(math.isfinite, group[arm].values()))
    assert len(out) == 10
    return out


def decompose():
    raw = read(HERE.parent / "bupt-multisequence/tables/scores.csv")
    groups = keyed(raw, "participant", "method",
                   ["ssim", "adj_ratio", "grad_mae", "adj_diff_mae", "psnr"])
    rows = []
    for pid, g in sorted(groups.items()):
        d, r, h = [g[k] for k in ("D", "R9", "H2")]
        a, b, c = [m["adj_ratio"] for m in (d, r, h)]
        # Triangle inequality applied to each pixel's signed through-plane difference.
        gap = (a+b)/2 - c
        assert gap >= -1e-6 and c >= abs(a-b)/2 - 1e-6
        # PSNR uses the per-person pooled MSE and unit data range.
        u, v, w = [10**(-m["psnr"]/10) for m in (d, r, h)]
        gain = (u+v)/2 - w
        assert gain >= -1e-6
        rows.append(dict(participant=pid, D=a, R9=b, pre=(a+b)/2, H2=c,
                         cancellation=gap, delta_ratio=c-a,
                         delta_ssim=h["ssim"]-d["ssim"],
                         delta_grad=h["grad_mae"]-d["grad_mae"],
                         delta_dev=abs(c-1)-abs(a-1),
                         delta_diff=h["adj_diff_mae"]-d["adj_diff_mae"],
                         mse_D=u, mse_R9=v, mse_H2=w, mse_gain=gain))
    return rows


def summarize(rows):
    for k in list(rows[0])[1:]:
        values = [r[k] for r in rows]
        print(k, "mean %.8f  min %.8f  max %.8f  positive %d" %
              (mean(values), min(values), max(values), sum(x>0 for x in values)))
    print("fraction of pooled pre-average amplitude cancelled:",
          sum(r["cancellation"] for r in rows)/sum(r["pre"] for r in rows))
    print("SSIM up, gradient error and amplitude deviation both up:",
          sum(r["delta_ssim"]>0 and r["delta_grad"]>0 and r["delta_dev"]>0 for r in rows))
    print("MSE below D:", sum(r["mse_H2"]<r["mse_D"] for r in rows))
    fields = ["ssim", "ratio", "diff_mae", "mae"]
    controls = keyed(read(HERE / "controls.csv"), "subject", "condition", fields)
    arms = ["reference", "noise_a", "noise_b", "average", "average_z10",
            "average_z25", "reference_z10", "reference_z25"]
    for g in controls.values():
        assert set(g) == set(arms)
        assert abs(g["reference"]["ssim"]-1)<1e-9 and g["reference"]["ratio"]==1
        g["noisy"] = {k: (g["noise_a"][k]+g["noise_b"][k])/2 for k in fields}
    for arm in ["noisy"]+arms:
        print(arm, *(f"{k}={mean(g[arm][k] for g in controls.values()):.6f}" for k in fields))
    for a,b in [("noisy","average"), ("average","average_z10"),
                ("average_z10","average_z25"), ("noisy","average_z10"),
                ("reference","reference_z10")]:
        print(a,b,"SSIM up, ratio down:",sum(g[b]["ssim"]>g[a]["ssim"] and
              g[b]["ratio"]<g[a]["ratio"] for g in controls.values()))


if __name__ == "__main__":
    rows = decompose()
    target = HERE / "paired.csv"
    if sys.argv[1:] == ["--write"]:
        with target.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    saved = read(target)
    assert len(saved) == len(rows)
    for a, b in zip(saved, rows):
        assert a["participant"] == b["participant"]
        assert all(abs(float(a[k])-b[k])<1e-12 for k in list(b)[1:])
    summarize(rows)
