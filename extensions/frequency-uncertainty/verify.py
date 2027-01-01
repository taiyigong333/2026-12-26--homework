"""Verify that saved frequency-domain and uncertainty tables match panels.npz."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def verify(panels_path: Path = analyze.DEFAULT_PANELS, out_dir: Path = HERE) -> None:
    tables_dir = out_dir / "tables"
    psd_file = tables_dir / "kcl_psd_summary.csv"
    cal_file = tables_dir / "kcl_uncertainty_calibration.csv"
    if not psd_file.exists() or not cal_file.exists():
        raise FileNotFoundError(
            "Missing generated tables. Run `python extensions/frequency-uncertainty/analyze.py kcl` first."
        )

    fresh = analyze.run_kcl(panels_path, out_dir, write_outputs=False)

    saved_psd = read_csv(psd_file)
    assert len(saved_psd) == len(fresh["psd_rows"]), "PSD row count mismatch"
    num_cols_psd = ("hfen", "ratio_low", "ratio_mid", "ratio_high", "log_psd_l1")
    for s, f in zip(saved_psd, fresh["psd_rows"]):
        assert s["seq"] == f["seq"] and s["subject"] == f["subject"] and s["method"] == f["method"]
        for col in num_cols_psd:
            assert abs(float(s[col]) - float(f[col])) < 1e-10, f"Mismatch in {col}"

    saved_cal = read_csv(cal_file)
    assert len(saved_cal) == len(fresh["cal_rows"]), "Calibration row count mismatch"
    num_cols_cal = (
        "spearman_rho",
        "pearson_r",
        "mae_all",
        "mae_top20",
        "mae_bot80",
        "top20_enrichment",
        "ause",
    )
    for s, f in zip(saved_cal, fresh["cal_rows"]):
        assert s["subject"] == f["subject"] and s["scheme"] == f["scheme"]
        for col in num_cols_cal:
            assert abs(float(s[col]) - float(f[col])) < 1e-10, f"Mismatch in {col}"

    print(f"Verified {len(saved_psd)} PSD rows and {len(saved_cal)} uncertainty rows (<1e-10 tolerance).")


if __name__ == "__main__":
    verify()
