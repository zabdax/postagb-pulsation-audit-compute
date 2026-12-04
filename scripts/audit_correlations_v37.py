#!/usr/bin/env python3
"""Audit 5: Exploratory rank correlations on locked v3.7 data.

Computes exact Spearman rank (rho, p) and Kendall tau (tau, p) correlations
of Q_50 and sigma_50 against T_eff, P_1, and RUWE-clean luminosity L across:
  (a) all 12 cool stars,
  (b) the 6 oscillatory SHO stars (oscillatory_vs_M4 == True), and
  (c) the 5 resolved oscillatory SHO stars (oscillatory_vs_M4 & resolved_Q).

Writes results strictly to results/validation_v37_stress/correlations_v37.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DELIV_DIR = (
    ROOT / "results" / "cloud_deliverables_v37"
    if (ROOT / "results" / "cloud_deliverables_v37").exists()
    else ROOT / "results" / "v37"
)
OUT_DIR = ROOT / "results" / "validation_v37_stress"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(DELIV_DIR / "results" / "cool_sample_results.csv")
    df["lum_ruwe_clean"] = np.where(df["ruwe_tier"] != "Exclude_L", df["lum"], np.nan)

    subsets = [
        ("all_12_cool", df),
        ("oscillatory_6", df[df["oscillatory_vs_M4"].astype(bool)]),
        ("resolved_osc_5", df[df["oscillatory_vs_M4"].astype(bool) & df["resolved_Q"].astype(bool)]),
    ]
    y_vars = [("Q_50", "Q_50"), ("sigma_50", "sigma_50")]
    x_vars = [("teff", "T_eff"), ("p1", "P_1"), ("lum_ruwe_clean", "L_ruwe_clean")]

    rows = []
    for sub_name, sub_df in subsets:
        for y_col, y_label in y_vars:
            for x_col, x_label in x_vars:
                valid = sub_df[[x_col, y_col, "target"]].dropna()
                n = len(valid)
                if n >= 3:
                    x = valid[x_col].to_numpy(dtype=float)
                    y = valid[y_col].to_numpy(dtype=float)
                    sp_res = spearmanr(x, y)
                    kt_res = kendalltau(x, y, method="auto")
                    rho, sp_p = float(sp_res.statistic), float(sp_res.pvalue)
                    tau, kt_p = float(kt_res.statistic), float(kt_res.pvalue)
                else:
                    rho = sp_p = tau = kt_p = np.nan
                rows.append({
                    "subset": sub_name,
                    "n_subset": len(sub_df),
                    "n_valid": n,
                    "y_var": y_label,
                    "x_var": x_label,
                    "spearman_rho": rho,
                    "spearman_p": sp_p,
                    "kendall_tau": tau,
                    "kendall_p": kt_p,
                    "targets_used": "; ".join(valid["target"].tolist()),
                })

    out_df = pd.DataFrame(rows)
    out_path = OUT_DIR / "correlations_v37.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out_df)} rows)")
    print(out_df[["subset", "n_valid", "y_var", "x_var", "spearman_rho", "spearman_p", "kendall_tau", "kendall_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
