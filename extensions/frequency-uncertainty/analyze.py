"""Frequency-domain (2D FFT Radial PSD, HFEN) and zero-cost uncertainty analysis.

Default mode (`kcl`) runs offline directly on the frozen KCL 100-epoch test slices
in `artifacts/epoch100/results/panels.npz` (no external data or GPU required).
Optional modes support local BUPT 0.2 T out-of-fold predictions (`bupt`) and
MC-Dropout inference with any KCL UNet checkpoint (`mc-dropout`).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.ndimage import gaussian_laplace
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_PANELS = REPO_ROOT / "artifacts" / "epoch100" / "results" / "panels.npz"
DEFAULT_SPLIT = REPO_ROOT / "splits" / "kcl_v1.json"

INK = "#102C44"
SECONDARY = "#496276"
RULE = "#D4E0E8"
TEAL = "#00796D"
BLUE = "#215AAA"
PURPLE = "#6B51A1"
MARK = "#BB5108"
SLATE = "#7A8B99"

# Normalized spatial frequency bands in cycles/pixel (Nyquist = 0.5).
FREQ_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("low", 0.0, 0.08),
    ("mid", 0.08, 0.25),
    ("high", 0.25, 0.50),
)

METHOD_LABELS = {
    "y_T1": "3 T 参考",
    "x_T1": "64 mT 低场",
    "A": "A · 像素重建 (L1)",
    "B": "B · 条件对抗",
    "C": "C · 感知约束",
    "D": "D · 结构约束",
    "AD_avg": "A+D 等权融合",
    "y_T2": "T2 3 T 参考",
    "x_T2": "T2 64 mT 低场",
    "T2": "T2 迁移微调",
}

METHOD_COLORS = {
    "y_T1": INK,
    "x_T1": SLATE,
    "A": BLUE,
    "B": MARK,
    "C": PURPLE,
    "D": TEAL,
    "AD_avg": "#D97706",
}


def configure_fonts() -> bool:
    """Configure a Chinese font when available; fall back gracefully to DejaVu Sans."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        (
            f
            for f in (
                "Microsoft YaHei",
                "Noto Sans CJK SC",
                "Source Han Sans CN",
                "SimHei",
                "WenQuanYi Zen Hei",
                "PingFang SC",
            )
            if f in available
        ),
        None,
    )
    has_cjk = family is not None
    plt.rcParams.update(
        {
            "font.family": family if has_cjk else "DejaVu Sans",
            "axes.unicode_minus": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": RULE,
        }
    )
    return has_cjk


def load_panels(path: Path) -> Dict[str, np.ndarray]:
    """Load and validate frozen KCL 100-epoch test slices from panels.npz."""
    keys = ["x_T1", "y_T1", "mask_T1", "x_T2", "y_T2", "mask_T2", "A", "B", "C", "D", "T2"]
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k], dtype=np.float32) for k in keys}
    for key, arr in arrays.items():
        if arr.shape != (4, 256, 256) or not np.isfinite(arr).all():
            raise ValueError(f"{key} requires four finite 256x256 slices, got {arr.shape}")
        if key.startswith("mask_"):
            arrays[key] = arr > 0
            if not arrays[key].any(axis=(1, 2)).all():
                raise ValueError(f"Empty foreground mask in {key}")
    return arrays


def radial_psd_2d(image: np.ndarray, mask: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Compute azimuthally averaged 2D FFT radial power spectral density.

    Parameters
    ----------
    image : 2D float array (H, W)
    mask : optional 2D bool array (H, W). When provided, the image is zero-meaned
        inside the mask and masked outside before applying a 2D Hann window to
        prevent background DC offset and boundary leakage.

    Returns
    -------
    freqs : 1D array of normalized spatial frequencies in (0, 0.5] cycles/pixel.
    psd : 1D array of mean power per radial bin (float64, >= 0).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D slice, got shape {img.shape}")
    h, w = img.shape
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != img.shape or not m.any():
            raise ValueError("Mask must match image shape and be non-empty")
        mean_val = float(img[m].mean())
        centered = np.where(m, img - mean_val, 0.0)
    else:
        centered = img - float(img.mean())

    wy = np.hanning(h)
    wx = np.hanning(w)
    window = np.outer(wy, wx)
    norm_factor = float(np.sum(window ** 2))
    spectrum = np.fft.fftshift(np.fft.fft2(centered * window))
    power2d = (np.abs(spectrum) ** 2) / max(norm_factor, 1e-12)

    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    r = np.rint(np.hypot(yy - cy, xx - cx)).astype(np.int64)
    max_r = min(cy, cx)
    valid = (r >= 1) & (r <= max_r)
    r_valid = r[valid]
    p_valid = power2d[valid]
    sums = np.bincount(r_valid, weights=p_valid, minlength=max_r + 1)[1 : max_r + 1]
    counts = np.bincount(r_valid, minlength=max_r + 1)[1 : max_r + 1]
    psd = sums / np.maximum(counts, 1)
    freqs = np.arange(1, max_r + 1, dtype=np.float64) / float(min(h, w))
    return freqs, psd


def hfen_score(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray, sigma: float = 1.5) -> float:
    """High-Frequency Error Norm (HFEN) using a 2D Laplacian-of-Gaussian filter."""
    pred_f = np.asarray(pred, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if pred_f.ndim == 2:
        log_pred = gaussian_laplace(pred_f, sigma=sigma)
        log_ref = gaussian_laplace(ref_f, sigma=sigma)
    elif pred_f.ndim == 3:
        log_pred = np.stack([gaussian_laplace(s, sigma=sigma) for s in pred_f], axis=0)
        log_ref = np.stack([gaussian_laplace(s, sigma=sigma) for s in ref_f], axis=0)
    else:
        raise ValueError(f"Expected 2D or 3D array, got {pred_f.ndim}D")
    diff_norm = float(np.linalg.norm((log_pred - log_ref)[m]))
    ref_norm = float(np.linalg.norm(log_ref[m]))
    if ref_norm <= 1e-12:
        raise ValueError("Reference LoG norm is zero inside mask")
    return diff_norm / ref_norm


def band_energy_ratios(
    freqs: np.ndarray, psd_pred: np.ndarray, psd_ref: np.ndarray
) -> Dict[str, float]:
    """Compute band-wise energy ratios (pred / ref) and log-PSD L1 distance."""
    eps = 1e-12
    out: Dict[str, float] = {}
    for name, f_lo, f_hi in FREQ_BANDS:
        sel = (freqs > f_lo) & (freqs <= f_hi)
        e_pred = float(np.sum(psd_pred[sel]))
        e_ref = float(np.sum(psd_ref[sel]))
        out[f"ratio_{name}"] = e_pred / max(e_ref, eps)
    out["log_psd_l1"] = float(np.mean(np.abs(np.log10(psd_pred + eps) - np.log10(psd_ref + eps))))
    return out


def uncertainty_calibration(
    uncertainty: np.ndarray,
    abs_error: np.ndarray,
    mask: np.ndarray,
    fractions: Iterable[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
) -> Dict[str, object]:
    """Evaluate pixel-wise uncertainty map against true absolute error inside mask.

    Returns Spearman rho, Pearson r, top-20% error enrichment ratio, sparsification
    curves (model vs oracle), and normalized AUSE (Area Under Sparsification Error).
    """
    m = np.asarray(mask, dtype=bool)
    u = np.asarray(uncertainty, dtype=np.float64)[m]
    e = np.asarray(abs_error, dtype=np.float64)[m]
    if u.size < 10:
        raise ValueError("Too few foreground pixels for uncertainty calibration")

    rho = float(spearmanr(u, e).statistic)
    r_val = float(pearsonr(u, e).statistic)
    if not math.isfinite(rho):
        rho = 0.0
    if not math.isfinite(r_val):
        r_val = 0.0

    thresh = float(np.quantile(u, 0.80))
    top_mask = u >= thresh
    bot_mask = ~top_mask
    mae_all = float(e.mean())
    mae_top20 = float(e[top_mask].mean()) if top_mask.any() else mae_all
    mae_bot80 = float(e[bot_mask].mean()) if bot_mask.any() else mae_all
    enrichment = mae_top20 / max(mae_bot80, 1e-12)

    order_u = np.argsort(u)
    order_e = np.argsort(e)
    e_sorted_u = e[order_u]
    e_sorted_e = e[order_e]
    n = e.size

    fracs = [float(f) for f in fractions]
    curve_u: List[float] = []
    curve_oracle: List[float] = []
    for f in fracs:
        keep = max(1, int(round(n * (1.0 - f))))
        curve_u.append(float(e_sorted_u[:keep].mean()) / max(mae_all, 1e-12))
        curve_oracle.append(float(e_sorted_e[:keep].mean()) / max(mae_all, 1e-12))

    gap = np.asarray(curve_u) - np.asarray(curve_oracle)
    ause = float(np.trapezoid(gap, fracs)) if hasattr(np, "trapezoid") else float(np.trapz(gap, fracs))

    return {
        "spearman_rho": rho,
        "pearson_r": r_val,
        "mae_all": mae_all,
        "mae_top20": mae_top20,
        "mae_bot80": mae_bot80,
        "top20_enrichment": enrichment,
        "ause": ause,
        "fractions": fracs,
        "curve_model": curve_u,
        "curve_oracle": curve_oracle,
    }


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_kcl_radial_psd(
    freqs: np.ndarray,
    mean_psds: Dict[str, np.ndarray],
    band_means: Dict[str, Dict[str, float]],
    out_path: Path,
    has_cjk: bool,
) -> None:
    """Render 2-panel Radial PSD and band energy ratio figure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)
    methods_order = ["y_T1", "x_T1", "A", "B", "C", "D", "AD_avg"]
    en_labels = {
        "y_T1": "3T Reference",
        "x_T1": "64mT Input",
        "A": "A (L1)",
        "B": "B (PatchGAN)",
        "C": "C (Perceptual)",
        "D": "D (L1+SSIM)",
        "AD_avg": "A+D Fusion",
    }

    ax1.axvspan(0.0, 0.08, color="#EFF6FF", alpha=0.75, zorder=0)
    ax1.axvspan(0.08, 0.25, color="#F0FDF4", alpha=0.75, zorder=0)
    ax1.axvspan(0.25, 0.50, color="#FFF7ED", alpha=0.75, zorder=0)
    for m in methods_order:
        lw = 2.4 if m in ("y_T1", "AD_avg", "D") else 1.5
        ls = "--" if m == "x_T1" else ("-." if m == "AD_avg" else "-")
        lbl = METHOD_LABELS[m] if has_cjk else en_labels[m]
        ax1.semilogy(freqs, mean_psds[m] + 1e-12, label=lbl, color=METHOD_COLORS[m], lw=lw, ls=ls)

    ax1.set_xlim(0.0, 0.50)
    ax1.set_xlabel("归一化空间频率 (cycles / pixel)" if has_cjk else "Normalized Spatial Frequency (cycles/px)")
    ax1.set_ylabel("径向平均功率谱密度 (log)" if has_cjk else "Radial Power Spectral Density (log)")
    ax1.set_title("KCL T1 径向功率谱对比（4 名测试者均值）" if has_cjk else "KCL T1 Radial PSD (4-Subject Mean)")
    ax1.grid(True, which="major", ls=":", alpha=0.5, color=RULE)
    ax1.legend(frameon=True, facecolor="white", edgecolor=RULE, fontsize=8.5, loc="lower left")

    compare_arms = ["x_T1", "A", "B", "C", "D", "AD_avg"]
    x = np.arange(len(compare_arms))
    width = 0.25
    band_colors = {"low": BLUE, "mid": TEAL, "high": MARK}
    band_titles = (
        {"low": "低频 (0–0.08)", "mid": "中频 (0.08–0.25)", "high": "高频 (0.25–0.50)"}
        if has_cjk
        else {"low": "Low (0-0.08)", "mid": "Mid (0.08-0.25)", "high": "High (0.25-0.50)"}
    )
    for idx, (bname, _, _) in enumerate(FREQ_BANDS):
        vals = [band_means[m][f"ratio_{bname}"] for m in compare_arms]
        ax2.bar(x + (idx - 1) * width, vals, width, label=band_titles[bname], color=band_colors[bname], alpha=0.9)

    ax2.axhline(1.0, color=INK, ls="--", lw=1.3, label="3 T 真值基准 (1.0)" if has_cjk else "3T Ref (1.0)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        ["低场", "A\nL1", "B\n对抗", "C\n感知", "D\n结构", "A+D\n融合"]
        if has_cjk
        else ["Input", "A", "B", "C", "D", "A+D"],
        fontsize=9,
    )
    ax2.set_ylabel("相对 3 T 频带能量比" if has_cjk else "Band Energy Ratio vs 3T")
    ax2.set_title("各频段能量保留率（<1 偏平滑，>1 含高频过冲）" if has_cjk else "Band Energy Ratio (<1 Smooth, >1 Overshoot)")
    ax2.grid(True, axis="y", ls=":", alpha=0.5, color=RULE)
    ax2.legend(frameon=True, facecolor="white", edgecolor=RULE, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_kcl_uncertainty(
    arrays: Dict[str, np.ndarray],
    cal_rows: List[Dict[str, object]],
    mean_curve_u: np.ndarray,
    mean_curve_oracle: np.ndarray,
    fractions: List[float],
    out_path: Path,
    has_cjk: bool,
) -> None:
    """Render 4-subject uncertainty vs true error heatmaps + sparsification curve."""
    fig = plt.figure(figsize=(13.0, 11.2), dpi=200)
    gs = fig.add_gridspec(5, 4, height_ratios=[1, 1, 1, 1, 1.15], hspace=0.28, wspace=0.08)

    col_titles = (
        ["3 T 参考", "A+D 融合预测", "真实绝对误差 |Pred - 3T|", "零成本不确定性 |A - D|"]
        if has_cjk
        else ["3T Reference", "A+D Fusion", "True Abs Error", "Uncertainty |A - D|"]
    )

    ad_avg = 0.5 * (arrays["A"] + arrays["D"])
    u_ad = np.abs(arrays["A"] - arrays["D"])
    err_ad = np.abs(ad_avg - arrays["y_T1"])

    for i in range(4):
        mask = arrays["mask_T1"][i]
        row_info = cal_rows[i]
        imgs = [
            (arrays["y_T1"][i], "gray", 0.0, 1.0),
            (ad_avg[i], "gray", 0.0, 1.0),
            (np.where(mask, err_ad[i], 0.0), "inferno", 0.0, 0.35),
            (np.where(mask, u_ad[i], 0.0), "magma", 0.0, max(float(np.quantile(u_ad[i][mask], 0.99)), 0.05)),
        ]
        for j, (im, cmap, vmin, vmax) in enumerate(imgs):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(col_titles[j], fontsize=10.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"S0{i+1}", fontsize=10, fontweight="bold", rotation=0, labelpad=20)
            if j == 3:
                ax.set_xlabel(
                    f"ρ={row_info['spearman_rho']:.3f} | Top20%×{row_info['top20_enrichment']:.2f}",
                    fontsize=8.5,
                    color=INK,
                )

    ax_sp = fig.add_subplot(gs[4, :])
    pct = [f * 100.0 for f in fractions]
    ax_sp.plot(pct, mean_curve_u, "-o", color=MARK, lw=2.2, label="按不确定性 |A - D| 剔除" if has_cjk else "Uncertainty |A - D|")
    ax_sp.plot(pct, mean_curve_oracle, "--s", color=TEAL, lw=2.0, label="理想上界 Oracle（按真实误差剔除）" if has_cjk else "Oracle (True Error)")
    ax_sp.fill_between(pct, mean_curve_oracle, mean_curve_u, color=MARK, alpha=0.12)
    ax_sp.set_xlabel("剔除高不确定像素比例 (%)" if has_cjk else "Fraction of High-Uncertainty Pixels Removed (%)")
    ax_sp.set_ylabel("剩余像素归一化 MAE" if has_cjk else "Normalized Remaining MAE")
    mean_ause = float(np.mean([r["ause"] for r in cal_rows]))
    ax_sp.set_title(
        f"稀疏化误差曲线（4 名测试者均值，AUSE = {mean_ause:.4f}）"
        if has_cjk
        else f"Sparsification Error Curve (4-Subject Mean, AUSE = {mean_ause:.4f})",
        fontsize=10.5,
    )
    ax_sp.grid(True, ls=":", alpha=0.5, color=RULE)
    ax_sp.legend(frameon=True, facecolor="white", edgecolor=RULE, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_kcl(panels_path: Path, out_dir: Path, write_outputs: bool = True) -> Dict[str, object]:
    """Run both frequency-domain and zero-cost uncertainty analyses on KCL panels.npz."""
    arrays = load_panels(panels_path)
    arrays["AD_avg"] = 0.5 * (arrays["A"] + arrays["D"])

    psd_rows: List[Dict[str, object]] = []
    t1_methods = ["x_T1", "A", "B", "C", "D", "AD_avg"]
    curve_accum: Dict[str, List[np.ndarray]] = {m: [] for m in ["y_T1", *t1_methods]}
    freqs_ref: np.ndarray | None = None

    for i in range(4):
        sid = f"S0{i+1}"
        mask = arrays["mask_T1"][i]
        ref = arrays["y_T1"][i]
        freqs, psd_ref = radial_psd_2d(ref, mask)
        freqs_ref = freqs
        curve_accum["y_T1"].append(psd_ref)
        for m in t1_methods:
            _, psd_m = radial_psd_2d(arrays[m][i], mask)
            curve_accum[m].append(psd_m)
            ratios = band_energy_ratios(freqs, psd_m, psd_ref)
            hfen = hfen_score(arrays[m][i], ref, mask)
            psd_rows.append(
                {
                    "seq": "T1",
                    "subject": sid,
                    "method": m,
                    "hfen": hfen,
                    **ratios,
                }
            )

    for i in range(4):
        sid = f"S0{i+1}"
        mask = arrays["mask_T2"][i]
        ref = arrays["y_T2"][i]
        freqs_t2, psd_ref = radial_psd_2d(ref, mask)
        for m in ("x_T2", "T2"):
            _, psd_m = radial_psd_2d(arrays[m][i], mask)
            ratios = band_energy_ratios(freqs_t2, psd_m, psd_ref)
            hfen = hfen_score(arrays[m][i], ref, mask)
            psd_rows.append(
                {
                    "seq": "T2",
                    "subject": sid,
                    "method": m,
                    "hfen": hfen,
                    **ratios,
                }
            )

    assert freqs_ref is not None
    mean_psds = {m: np.mean(np.stack(v, axis=0), axis=0) for m, v in curve_accum.items()}
    band_means: Dict[str, Dict[str, float]] = {}
    for m in t1_methods:
        sub = [r for r in psd_rows if r["seq"] == "T1" and r["method"] == m]
        band_means[m] = {
            k: float(np.mean([r[k] for r in sub]))
            for k in ("hfen", "ratio_low", "ratio_mid", "ratio_high", "log_psd_l1")
        }

    cal_rows: List[Dict[str, object]] = []
    ad_cal_rows: List[Dict[str, object]] = []
    curves_u: List[List[float]] = []
    curves_o: List[List[float]] = []
    fracs: List[float] = []

    stack_abcd = np.stack([arrays["A"], arrays["B"], arrays["C"], arrays["D"]], axis=0)
    u_abcd = np.std(stack_abcd, axis=0)
    u_ad = np.abs(arrays["A"] - arrays["D"])
    err_ad = np.abs(arrays["AD_avg"] - arrays["y_T1"])
    err_d = np.abs(arrays["D"] - arrays["y_T1"])

    for i in range(4):
        sid = f"S0{i+1}"
        mask = arrays["mask_T1"][i]
        for scheme, u_map, e_map in (
            ("dual_AD_vs_AD_err", u_ad[i], err_ad[i]),
            ("ens4_ABCD_vs_D_err", u_abcd[i], err_d[i]),
            ("ens4_ABCD_vs_AD_err", u_abcd[i], err_ad[i]),
        ):
            cal = uncertainty_calibration(u_map, e_map, mask)
            row = {
                "subject": sid,
                "scheme": scheme,
                "spearman_rho": cal["spearman_rho"],
                "pearson_r": cal["pearson_r"],
                "mae_all": cal["mae_all"],
                "mae_top20": cal["mae_top20"],
                "mae_bot80": cal["mae_bot80"],
                "top20_enrichment": cal["top20_enrichment"],
                "ause": cal["ause"],
            }
            cal_rows.append(row)
            if scheme == "dual_AD_vs_AD_err":
                ad_cal_rows.append(row)
                curves_u.append(cal["curve_model"])
                curves_o.append(cal["curve_oracle"])
                fracs = cal["fractions"]

    if write_outputs:
        tables_dir = out_dir / "tables"
        figs_dir = out_dir / "figures"
        write_csv(tables_dir / "kcl_psd_summary.csv", psd_rows)

        curve_rows = []
        for idx, f in enumerate(freqs_ref):
            item: Dict[str, object] = {"freq_cycles_per_px": float(f)}
            for m, vals in mean_psds.items():
                item[m] = float(vals[idx])
            curve_rows.append(item)
        write_csv(tables_dir / "kcl_psd_curves.csv", curve_rows)
        write_csv(tables_dir / "kcl_uncertainty_calibration.csv", cal_rows)

        has_cjk = configure_fonts()
        plot_kcl_radial_psd(freqs_ref, mean_psds, band_means, figs_dir / "kcl_radial_psd.png", has_cjk)
        plot_kcl_uncertainty(
            arrays,
            ad_cal_rows,
            np.mean(np.asarray(curves_u), axis=0),
            np.mean(np.asarray(curves_o), axis=0),
            fracs,
            figs_dir / "kcl_uncertainty_maps.png",
            has_cjk,
        )

    return {
        "psd_rows": psd_rows,
        "band_means": band_means,
        "cal_rows": cal_rows,
    }


def run_bupt(pred_dir: Path, ref_dir: Path, out_dir: Path) -> None:
    """Run Radial PSD, HFEN, and |D - R9| / H4 uncertainty analysis on local BUPT predictions.

    Expects:
      pred_dir/<sid>/{input,D,R9,H2,H4}.npy  (shape (15, 256, 256), float32)
      optional pred_dir/<sid>/{D_mirrored,R9_mirrored}.npy
      ref_dir/<sid>.npz containing keys `y` and `mask` (shape (15, 256, 256)).
    """
    subject_dirs = sorted(p for p in pred_dir.iterdir() if p.is_dir() and (p / "H2.npy").exists())
    if not subject_dirs:
        raise FileNotFoundError(f"No subject prediction directories with H2.npy found in {pred_dir}")

    psd_rows: List[Dict[str, object]] = []
    cal_rows: List[Dict[str, object]] = []

    for sdir in subject_dirs:
        sid = sdir.name
        ref_file = ref_dir / f"{sid}.npz"
        if not ref_file.exists():
            raise FileNotFoundError(f"Missing reference file {ref_file}")
        with np.load(ref_file, allow_pickle=False) as ref_data:
            y = np.asarray(ref_data["y"], dtype=np.float32)
            mask = np.asarray(ref_data["mask"], dtype=bool)

        preds = {
            m: np.load(sdir / f"{m}.npy")
            for m in ("input", "D", "R9", "H2", "H4")
            if (sdir / f"{m}.npy").exists()
        }
        ref_psds = [radial_psd_2d(y[z], mask[z]) for z in range(y.shape[0])]
        freqs = ref_psds[0][0]
        mean_ref_psd = np.mean([p for _, p in ref_psds], axis=0)

        for m, vol in preds.items():
            m_psd = np.mean([radial_psd_2d(vol[z], mask[z])[1] for z in range(vol.shape[0])], axis=0)
            ratios = band_energy_ratios(freqs, m_psd, mean_ref_psd)
            hfen = hfen_score(vol, y, mask)
            psd_rows.append({"subject": sid, "method": m, "hfen": hfen, **ratios})

        if "D" in preds and "R9" in preds and "H2" in preds:
            u_dual = np.abs(preds["D"] - preds["R9"])
            e_h2 = np.abs(preds["H2"] - y)
            cal = uncertainty_calibration(u_dual, e_h2, mask)
            cal_rows.append(
                {
                    "subject": sid,
                    "scheme": "bupt_dual_D_R9_vs_H2_err",
                    **{k: cal[k] for k in ("spearman_rho", "pearson_r", "mae_all", "mae_top20", "mae_bot80", "top20_enrichment", "ause")},
                }
            )

        d_mir = sdir / "D_mirrored.npy"
        r_mir = sdir / "R9_mirrored.npy"
        if d_mir.exists() and r_mir.exists() and "H4" in preds:
            stack4 = np.stack([preds["D"], np.load(d_mir), preds["R9"], np.load(r_mir)], axis=0)
            u_h4 = np.std(stack4, axis=0)
            e_h4 = np.abs(preds["H4"] - y)
            cal = uncertainty_calibration(u_h4, e_h4, mask)
            cal_rows.append(
                {
                    "subject": sid,
                    "scheme": "bupt_ens4_H4_vs_H4_err",
                    **{k: cal[k] for k in ("spearman_rho", "pearson_r", "mae_all", "mae_top20", "mae_bot80", "top20_enrichment", "ause")},
                }
            )

    write_csv(out_dir / "tables" / "bupt_psd_summary.csv", psd_rows)
    if cal_rows:
        write_csv(out_dir / "tables" / "bupt_uncertainty_calibration.csv", cal_rows)
    print(f"BUPT analysis finished for {len(subject_dirs)} subjects -> {out_dir / 'tables'}")


def enable_mc_dropout_only(model) -> int:
    """Keep BatchNorm in eval mode while enabling only Dropout layers for MC-Dropout."""
    import torch.nn as nn

    model.eval()
    count = 0
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()
            count += 1
    return count


def run_mc_dropout(
    checkpoint: Path,
    panels_path: Path,
    out_dir: Path,
    mc_samples: int = 10,
    seed: int = 42,
    seq: str = "T1",
) -> None:
    """Run MC-Dropout uncertainty estimation on KCL panels.npz using a saved UNet checkpoint."""
    import sys
    import torch

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from kcl_mri.models import UNet

    arrays = load_panels(panels_path)
    x_np = arrays[f"x_{seq}"]
    y_np = arrays[f"y_{seq}"]
    mask_np = arrays[f"mask_{seq}"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location=device)
    weights = state["model"] if isinstance(state, dict) and "model" in state else state
    model = UNet().to(device)
    model.load_state_dict(weights)
    n_drop = enable_mc_dropout_only(model)
    if n_drop == 0:
        raise RuntimeError("Model contains no Dropout layers for MC-Dropout")

    torch.manual_seed(seed)
    x_tensor = torch.from_numpy(x_np[:, None, :, :]).to(device)
    samples = []
    with torch.inference_mode():
        for _ in range(mc_samples):
            samples.append(model(x_tensor).cpu().numpy()[:, 0])
    stack = np.stack(samples, axis=0)
    mc_mean = stack.mean(axis=0)
    mc_std = stack.std(axis=0)

    rows = []
    for i in range(4):
        cal = uncertainty_calibration(mc_std[i], np.abs(mc_mean[i] - y_np[i]), mask_np[i])
        rows.append(
            {
                "subject": f"S0{i+1}",
                "scheme": f"mc_dropout_{seq}_T{mc_samples}",
                **{k: cal[k] for k in ("spearman_rho", "pearson_r", "mae_all", "mae_top20", "mae_bot80", "top20_enrichment", "ause")},
            }
        )
    write_csv(out_dir / "tables" / f"kcl_mc_dropout_{seq.lower()}.csv", rows)
    print(f"MC-Dropout ({mc_samples} passes, {n_drop} Dropout layers) saved -> {out_dir / 'tables'}")


def print_summary(result: Dict[str, object]) -> None:
    print("=== KCL T1 Frequency-Domain Summary (4-Subject Mean) ===")
    print(f"{'Method':<10} {'HFEN↓':>8} {'Low':>8} {'Mid':>8} {'High':>8} {'LogPSD_L1↓':>11}")
    for m, stats in result["band_means"].items():
        print(
            f"{m:<10} {stats['hfen']:8.4f} {stats['ratio_low']:8.3f} "
            f"{stats['ratio_mid']:8.3f} {stats['ratio_high']:8.3f} {stats['log_psd_l1']:11.4f}"
        )
    print("\n=== KCL T1 Zero-Cost Uncertainty Calibration (4-Subject Mean) ===")
    schemes = sorted({r["scheme"] for r in result["cal_rows"]})
    print(f"{'Scheme':<24} {'Spearman ρ↑':>12} {'Pearson r↑':>11} {'Top20%×↑':>10} {'AUSE↓':>9}")
    for sc in schemes:
        sub = [r for r in result["cal_rows"] if r["scheme"] == sc]
        print(
            f"{sc:<24} "
            f"{np.mean([r['spearman_rho'] for r in sub]):12.4f} "
            f"{np.mean([r['pearson_r'] for r in sub]):11.4f} "
            f"{np.mean([r['top20_enrichment'] for r in sub]):10.3f} "
            f"{np.mean([r['ause'] for r in sub]):9.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Frequency-domain PSD/HFEN and zero-cost uncertainty analysis.")
    sub = parser.add_subparsers(dest="mode")

    p_kcl = sub.add_parser("kcl", help="Run offline on frozen KCL artifacts/epoch100/results/panels.npz")
    p_kcl.add_argument("--panels", type=Path, default=DEFAULT_PANELS)
    p_kcl.add_argument("--out", type=Path, default=HERE)
    p_kcl.add_argument("--no-write", action="store_true")

    p_bupt = sub.add_parser("bupt", help="Run on local BUPT 0.2T out-of-fold predictions")
    p_bupt.add_argument("--pred-dir", type=Path, required=True)
    p_bupt.add_argument("--ref-dir", type=Path, required=True)
    p_bupt.add_argument("--out", type=Path, default=HERE)

    p_mc = sub.add_parser("mc-dropout", help="Run MC-Dropout uncertainty on KCL panels.npz with a checkpoint")
    p_mc.add_argument("--checkpoint", type=Path, required=True)
    p_mc.add_argument("--panels", type=Path, default=DEFAULT_PANELS)
    p_mc.add_argument("--out", type=Path, default=HERE)
    p_mc.add_argument("--mc-samples", type=int, default=10)
    p_mc.add_argument("--seed", type=int, default=42)
    p_mc.add_argument("--seq", choices=("T1", "T2"), default="T1")

    args = parser.parse_args()
    mode = args.mode or "kcl"
    if mode == "kcl":
        panels_path = getattr(args, "panels", DEFAULT_PANELS)
        out_dir = getattr(args, "out", HERE)
        write_outputs = not getattr(args, "no_write", False)
        res = run_kcl(panels_path, out_dir, write_outputs=write_outputs)
        print_summary(res)
    elif mode == "bupt":
        run_bupt(args.pred_dir, args.ref_dir, args.out)
    elif mode == "mc-dropout":
        run_mc_dropout(args.checkpoint, args.panels, args.out, args.mc_samples, args.seed, args.seq)


if __name__ == "__main__":
    main()
