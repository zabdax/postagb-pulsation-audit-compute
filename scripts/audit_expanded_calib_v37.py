#!/usr/bin/env python3
"""Audit 3: Expanded injection-recovery and model-misspecification grid.

Runs on two bracketing real observing cadences:
  - IRAS 07134+1005 (9.31 yr, top-2 bands)
  - IRAS 04296+3429 (16.96 yr, top-2 bands)

Supports sharded cloud execution (--shard-idx, --num-shards) and --assemble.
Writes strictly to:
  - results/validation_v37_stress/expanded_calibration.csv
  - results/validation_v37_stress/expanded_calibration_summary.csv
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _ev in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_ev, "1")

import celerite2
import numpy as np
import pandas as pd
from celerite2 import terms
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
DELIV_DIR = (
    ROOT / "results" / "cloud_deliverables_v37"
    if (ROOT / "results" / "cloud_deliverables_v37").exists()
    else ROOT / "results" / "v37"
)
OUT_DIR = ROOT / "results" / "validation_v37_stress"
CKPT_DIR = OUT_DIR / "ckpt_audit3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def _import_p37():
    cwd_tmp = OUT_DIR / "_pipeline_cwd"
    cwd_tmp.mkdir(parents=True, exist_ok=True)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    prev = os.getcwd()
    os.chdir(cwd_tmp)
    try:
        import pipeline.kaggle_q1_postagb_pipeline_v37 as p37
    finally:
        os.chdir(prev)
    return p37


P37 = _import_p37()


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05):
    if n <= 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _detrend_syn(lc_base, y_syn, mode="linear", sigma_clip=False):
    df_syn = pd.DataFrame({
        "t": lc_base["t"],
        "mag": y_syn,
        "err": lc_base["err"],
        "band": [lc_base["bands"][b] for b in lc_base["b_idx"]],
        "source": "syn",
    })
    return P37.clean_and_detrend(df_syn, mode=mode, sigma_clip=sigma_clip, mask_bright_sp2=False)


def _fit_bundle(lc, seeds, fit_models, rstate):
    nlive = P37.CONFIG["nlive_inj"]
    dlogz = P37.CONFIG["dlogz_inj"]
    maxcall = P37.CONFIG["maxcall_inj"]
    out = {}
    for m in fit_models:
        if m == "M1":
            out["M1"] = P37.fit_linear_or_chirp_model(lc, seeds, "M1", nlive, dlogz, rstate, maxcall=maxcall)
        elif m in ("M2", "M4"):
            out[m] = P37.fit_gp_model(lc, seeds, m, False, nlive, dlogz, rstate, maxcall=maxcall)
    return out


def _make_record(regime, subregime, win_name, lc, truth, idx, amp, q_true, p2_over_p1, variant, res_dict, extra=None):
    m1 = res_dict.get("M1")
    m2 = res_dict.get("M2")
    m4 = res_dict.get("M4")
    p1_ref = extra.get("p1_ref", 85.0) if extra else 85.0
    q_res = lc["baseline"] / (P37.CONFIG["q_res_factor"] * p1_ref)
    ess_vals = [v["ess"] for v in res_dict.values()]
    hits = any(bool(v.get("hit_maxcall", False)) for v in res_dict.values())
    row = {
        "regime": regime,
        "subregime": subregime,
        "window": win_name,
        "variant": variant,
        "rep_idx": idx,
        "n_obs": int(lc["n_obs"]),
        "baseline_d": float(lc["baseline"]),
        "truth": truth,
        "amp": float(amp),
        "Q_true": float(q_true) if q_true is not None else np.nan,
        "p2_over_p1": float(p2_over_p1) if p2_over_p1 is not None else np.nan,
        "lnz_M1": float(m1["lnz"]) if m1 else np.nan,
        "lnz_M2": float(m2["lnz"]) if m2 else np.nan,
        "lnz_M4": float(m4["lnz"]) if m4 else np.nan,
        "dlnz_M1_M2": float(m1["lnz"] - m2["lnz"]) if (m1 and m2) else np.nan,
        "dlnz_M2_M4": float(m2["lnz"] - m4["lnz"]) if (m2 and m4) else np.nan,
        "Q_50": float(m2["Q_50"]) if m2 else np.nan,
        "Q_95": float(m2["Q_95"]) if m2 else np.nan,
        "Q_res": float(q_res),
        "sigma_50": float(m2["sigma_50"]) if m2 else np.nan,
        "min_ess": float(min(ess_vals)),
        "hit_maxcall": bool(hits),
    }
    if extra:
        for k, v in extra.items():
            if k != "p1_ref":
                row[k] = v
    return row


def _run_batch_task(task):
    batch_id, win_canon, win_name, lc_base, spec, seed_int = task
    ckpt_file = CKPT_DIR / f"{batch_id}.json"
    if ckpt_file.exists():
        print(f"  [RESUME] {batch_id}", flush=True)
        return json.loads(ckpt_file.read_text(encoding="utf-8"))

    t_start = time.time()
    rng = np.random.default_rng(seed_int)
    t, err, b_idx, nb = lc_base["t"], lc_base["err"], lc_base["b_idx"], lc_base["n_bands"]
    s_true = np.ones(nb)
    if nb > 1:
        s_true[1:] = 0.78
    s_vec = s_true[b_idx]
    dt = t - 0.5 * (t.min() + t.max())
    t_norm = dt / max(0.5 * lc_base["baseline"], 1.0)

    kind = spec["kind"]
    n_rep = spec["n_rep"]
    rep_offset = spec.get("rep_offset", 0)
    rows = []

    if kind == "low_amp_M1":
        p1, p2, a1, a2 = 85.0, 89.25, 0.03, 0.015
        seeds = {"p1": p1, "p2": p2, "amp1": a1, "amp2": a2, "ratio": p2 / p1}
        for i in range(n_rep):
            ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, 2)
            y_syn = s_vec * (a1 * np.cos(2.0 * np.pi * dt / p1 + ph1) + a2 * np.cos(2.0 * np.pi * dt / p2 + ph2)) + rng.normal(0.0, np.hypot(err, 0.015))
            lc_syn = dict(lc_base, y=y_syn)
            res = _fit_bundle(lc_syn, seeds, ("M1", "M2", "M4"), rng)
            rows.append(_make_record("low_amp_A003", "low_amp_A003_M1", win_name, lc_syn, "M1", rep_offset + i, a1, np.inf, p2 / p1, "raw", res))

    elif kind == "low_amp_M2":
        p1, p2, sig, q_true = 85.0, 89.25, 0.03, float(spec["Q_true"])
        seeds = {"p1": p1, "p2": p2, "amp1": sig, "amp2": 0.5 * sig, "ratio": p2 / p1}
        gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=sig, rho=p1, Q=q_true), mean=0.0)
        gp.compute(t, diag=(err ** 2 + 0.015 ** 2) / (s_vec ** 2))
        for i in range(n_rep):
            y_syn = s_vec * P37.draw_gp_sample(gp, len(t), rng)
            lc_syn = dict(lc_base, y=y_syn)
            res = _fit_bundle(lc_syn, seeds, ("M1", "M2", "M4"), rng)
            rows.append(_make_record("low_amp_A003", f"low_amp_A003_M2_Q{int(q_true)}", win_name, lc_syn, f"M2_Q{int(q_true)}", rep_offset + i, sig, q_true, p2 / p1, "raw", res))

    elif kind == "ratio_M1":
        p1, ratio, a1, a2 = 85.0, float(spec["ratio"]), 0.06, 0.03
        p2 = p1 * ratio
        sub = f"ratio_{int(round(ratio * 100))}_M1"
        seeds = {"p1": p1, "p2": p2, "amp1": a1, "amp2": a2, "ratio": ratio}
        for i in range(n_rep):
            ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, 2)
            y_syn = s_vec * (a1 * np.cos(2.0 * np.pi * dt / p1 + ph1) + a2 * np.cos(2.0 * np.pi * dt / p2 + ph2)) + rng.normal(0.0, np.hypot(err, 0.015))
            lc_syn = dict(lc_base, y=y_syn)
            res = _fit_bundle(lc_syn, seeds, ("M1", "M2", "M4"), rng)
            rows.append(_make_record("period_ratio_A006", sub, win_name, lc_syn, "M1", rep_offset + i, a1, np.inf, ratio, "raw", res))

    elif kind == "ratio_M2":
        p1, ratio, sig, q_true = 85.0, float(spec["ratio"]), 0.06, 2.0
        p2 = p1 * ratio
        sub = f"ratio_{int(round(ratio * 100))}_M2_Q2"
        seeds = {"p1": p1, "p2": p2, "amp1": sig, "amp2": 0.5 * sig, "ratio": ratio}
        gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=sig, rho=p1, Q=q_true), mean=0.0)
        gp.compute(t, diag=(err ** 2 + 0.015 ** 2) / (s_vec ** 2))
        for i in range(n_rep):
            y_syn = s_vec * P37.draw_gp_sample(gp, len(t), rng)
            lc_syn = dict(lc_base, y=y_syn)
            res = _fit_bundle(lc_syn, seeds, ("M1", "M2", "M4"), rng)
            rows.append(_make_record("period_ratio_A006", sub, win_name, lc_syn, "M2_Q2", rep_offset + i, sig, q_true, ratio, "raw", res))

    elif kind == "outliers_4sig":
        p1, p2, a1, a2 = 85.0, 89.25, 0.08, 0.04
        seeds = {"p1": p1, "p2": p2, "amp1": a1, "amp2": a2, "ratio": p2 / p1}
        n_out = max(1, int(round(0.05 * len(t))))
        for i in range(n_rep):
            ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, 2)
            y_clean = s_vec * (a1 * np.cos(2.0 * np.pi * dt / p1 + ph1) + a2 * np.cos(2.0 * np.pi * dt / p2 + ph2)) + rng.normal(0.0, np.hypot(err, 0.015))
            sig_y = float(np.std(y_clean))
            y_out = y_clean.copy()
            out_idx = rng.choice(len(t), size=n_out, replace=False)
            out_signs = rng.choice([-1.0, 1.0], size=n_out)
            y_out[out_idx] += out_signs * (4.0 * sig_y)

            lc_unclip = _detrend_syn(lc_base, y_out, mode="linear", sigma_clip=False)
            res_u = _fit_bundle(lc_unclip, seeds, ("M1", "M2"), rng)
            rows.append(_make_record(
                "misspec_outliers_4sig", "outliers_unclipped", win_name, lc_unclip, "M1", rep_offset + i, a1, np.inf, p2 / p1, "unclipped", res_u,
                extra={"outlier_amp_mag": 4.0 * sig_y, "n_outliers": n_out}
            ))

            lc_clip = _detrend_syn(lc_base, y_out, mode="linear", sigma_clip=True)
            res_c = _fit_bundle(lc_clip, seeds, ("M1", "M2"), rng)
            rows.append(_make_record(
                "misspec_outliers_4sig", "outliers_clip3sig", win_name, lc_clip, "M1", rep_offset + i, a1, np.inf, p2 / p1, "clip3sig", res_c,
                extra={"outlier_amp_mag": 4.0 * sig_y, "n_clipped": len(t) - lc_clip["n_obs"]}
            ))

    elif kind == "aperiodic_ou":
        sig = 0.08
        for i in range(n_rep):
            tau_true = float(math.exp(rng.uniform(math.log(20.0), math.log(150.0))))
            gp = celerite2.GaussianProcess(terms.RealTerm(a=sig ** 2, c=1.0 / tau_true), mean=0.0)
            gp.compute(t, diag=(err ** 2 + 0.015 ** 2) / (s_vec ** 2))
            y_syn = s_vec * P37.draw_gp_sample(gp, len(t), rng)
            lc_syn = _detrend_syn(lc_base, y_syn, mode="linear", sigma_clip=False)
            seeds = P37.gls_prewhiten_seeds(lc_syn, P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"])
            res = _fit_bundle(lc_syn, seeds, ("M2", "M4"), rng)
            rows.append(_make_record(
                "misspec_aperiodic_null", "aperiodic_RealTerm_OU", win_name, lc_syn, "RealTerm_OU", rep_offset + i, sig, 0.5, seeds["ratio"], "linear", res,
                extra={"p1_ref": seeds["p1"], "tau_true_d": tau_true, "p1_gls": seeds["p1"]}
            ))

    elif kind == "aperiodic_sho_overdamped":
        sig, q_true = 0.08, 0.35
        for i in range(n_rep):
            rho_true = float(math.exp(rng.uniform(math.log(40.0), math.log(150.0))))
            gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=sig, rho=rho_true, Q=q_true), mean=0.0)
            gp.compute(t, diag=(err ** 2 + 0.015 ** 2) / (s_vec ** 2))
            y_syn = s_vec * P37.draw_gp_sample(gp, len(t), rng)
            lc_syn = _detrend_syn(lc_base, y_syn, mode="linear", sigma_clip=False)
            seeds = P37.gls_prewhiten_seeds(lc_syn, P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"])
            res = _fit_bundle(lc_syn, seeds, ("M2", "M4"), rng)
            rows.append(_make_record(
                "misspec_aperiodic_null", "aperiodic_SHO_Q035", win_name, lc_syn, "SHO_Q035", rep_offset + i, sig, q_true, seeds["ratio"], "linear", res,
                extra={"p1_ref": seeds["p1"], "rho_true_d": rho_true, "p1_gls": seeds["p1"]}
            ))

    elif kind == "harmonic_cubic_trend":
        p1, p2, a1, a2, ah = 85.0, 89.25, 0.08, 0.04, 0.016
        seeds = {"p1": p1, "p2": p2, "amp1": a1, "amp2": a2, "ratio": p2 / p1}
        cubic_trend = 0.10 * (t_norm ** 3)
        for i in range(n_rep):
            ph1, ph2, phh = rng.uniform(0.0, 2.0 * np.pi, 3)
            y_raw = (
                s_vec * (a1 * np.cos(2.0 * np.pi * dt / p1 + ph1) + a2 * np.cos(2.0 * np.pi * dt / p2 + ph2) + ah * np.cos(4.0 * np.pi * dt / p1 + phh))
                + cubic_trend
                + rng.normal(0.0, np.hypot(err, 0.015))
            )
            lc_lin = _detrend_syn(lc_base, y_raw, mode="linear", sigma_clip=False)
            gls_lin = P37.gls_prewhiten_seeds(lc_lin, P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"])
            res_l = _fit_bundle(lc_lin, seeds, ("M1", "M2"), rng)
            rows.append(_make_record(
                "misspec_harmonic_cubic", "harmonic_cubic_linear", win_name, lc_lin, "M1_harm_cubic", rep_offset + i, a1, np.inf, p2 / p1, "linear", res_l,
                extra={"has_slow_power": gls_lin["has_slow_power"], "p1_gls": gls_lin["p1"]}
            ))

            lc_spl = _detrend_syn(lc_base, y_raw, mode="spline500", sigma_clip=False)
            res_s = _fit_bundle(lc_spl, seeds, ("M1", "M2"), rng)
            rows.append(_make_record(
                "misspec_harmonic_cubic", "harmonic_cubic_spline500", win_name, lc_spl, "M1_harm_cubic", rep_offset + i, a1, np.inf, p2 / p1, "spline500", res_s,
                extra={"has_slow_power": gls_lin["has_slow_power"]}
            ))

    ckpt_file.write_text(json.dumps({"elapsed_s": time.time() - t_start, "rows": rows}, indent=2), encoding="utf-8")
    print(f"  [BATCH DONE] {batch_id} -> {len(rows)} rows in {time.time() - t_start:.1f}s", flush=True)
    return {"elapsed_s": time.time() - t_start, "rows": rows}


def summarize_clopper_pearson(df: pd.DataFrame) -> pd.DataFrame:
    sum_rows = []
    for (sub, win), grp in df.groupby(["subregime", "window"], sort=False):
        n = len(grp)
        truth = str(grp["truth"].iloc[0])
        if truth.startswith("M1") or truth == "M1_harm_cubic":
            k_m1_win = int((grp["dlnz_M1_M2"] >= 5.0).sum())
            k_false_m2 = int((grp["dlnz_M1_M2"] <= -5.0).sum())
            lo, hi = clopper_pearson_ci(k_m1_win, n)
            f_lo, f_hi = clopper_pearson_ci(k_false_m2, n)
            metric = "M1_recovery_dlnZ_ge_5"
            k_val, rate, ci_lo, ci_hi = k_m1_win, k_m1_win / n, lo, hi
            extra = {"false_M2_k": k_false_m2, "false_M2_rate": k_false_m2 / n, "false_M2_ci95_lo": f_lo, "false_M2_ci95_hi": f_hi}
        elif truth.startswith("M2"):
            k_false_m1 = int((grp["dlnz_M1_M2"] >= 5.0).sum())
            k_m2_win = int((grp["dlnz_M1_M2"] <= -5.0).sum())
            k_osc = int((grp["dlnz_M2_M4"] >= 5.0).sum()) if grp["dlnz_M2_M4"].notna().any() else 0
            k_res = int((grp["Q_95"] <= grp["Q_res"]).sum())
            lo, hi = clopper_pearson_ci(k_false_m1, n)
            metric = "M1_false_positive_dlnZ_ge_5"
            k_val, rate, ci_lo, ci_hi = k_false_m1, k_false_m1 / n, lo, hi
            osc_lo, osc_hi = clopper_pearson_ci(k_osc, n)
            res_lo, res_hi = clopper_pearson_ci(k_res, n)
            extra = {
                "M2_vs_M1_k": k_m2_win,
                "osc_M2_vs_M4_k": k_osc, "osc_M2_vs_M4_rate": k_osc / n, "osc_ci95_lo": osc_lo, "osc_ci95_hi": osc_hi,
                "Q_resolved_k": k_res, "Q_resolved_rate": k_res / n, "Q_res_ci95_lo": res_lo, "Q_res_ci95_hi": res_hi,
            }
        else:
            k_false_osc = int((grp["dlnz_M2_M4"] >= 5.0).sum())
            lo, hi = clopper_pearson_ci(k_false_osc, n)
            metric = "false_oscillation_dlnZ_M2_M4_ge_5"
            k_val, rate, ci_lo, ci_hi = k_false_osc, k_false_osc / n, lo, hi
            extra = {"aperiodic_M4_win_k": int((grp["dlnz_M2_M4"] <= -5.0).sum())}

        r = {
            "subregime": sub,
            "window": win,
            "n": n,
            "metric": metric,
            "k": k_val,
            "rate": rate,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "dlnz_M1_M2_med": float(grp["dlnz_M1_M2"].median()) if grp["dlnz_M1_M2"].notna().any() else np.nan,
            "dlnz_M1_M2_min": float(grp["dlnz_M1_M2"].min()) if grp["dlnz_M1_M2"].notna().any() else np.nan,
            "dlnz_M1_M2_max": float(grp["dlnz_M1_M2"].max()) if grp["dlnz_M1_M2"].notna().any() else np.nan,
            "dlnz_M2_M4_med": float(grp["dlnz_M2_M4"].median()) if grp["dlnz_M2_M4"].notna().any() else np.nan,
            "dlnz_M2_M4_max": float(grp["dlnz_M2_M4"].max()) if grp["dlnz_M2_M4"].notna().any() else np.nan,
            "Q50_med": float(grp["Q_50"].median()) if grp["Q_50"].notna().any() else np.nan,
            "min_ess": float(grp["min_ess"].min()),
            "n_hit_maxcall": int(grp["hit_maxcall"].sum()),
        }
        r.update(extra)
        sum_rows.append(r)

    for sub, grp in df.groupby("subregime", sort=False):
        n = len(grp)
        truth = str(grp["truth"].iloc[0])
        if truth.startswith("M1") or truth == "M1_harm_cubic":
            k_val = int((grp["dlnz_M1_M2"] >= 5.0).sum())
            metric = "M1_recovery_dlnZ_ge_5"
            k_fm2 = int((grp["dlnz_M1_M2"] <= -5.0).sum())
            flo, fhi = clopper_pearson_ci(k_fm2, n)
            extra = {"false_M2_k": k_fm2, "false_M2_rate": k_fm2 / n, "false_M2_ci95_lo": flo, "false_M2_ci95_hi": fhi}
        elif truth.startswith("M2"):
            k_val = int((grp["dlnz_M1_M2"] >= 5.0).sum())
            metric = "M1_false_positive_dlnZ_ge_5"
            k_osc = int((grp["dlnz_M2_M4"] >= 5.0).sum()) if grp["dlnz_M2_M4"].notna().any() else 0
            k_res = int((grp["Q_95"] <= grp["Q_res"]).sum())
            olo, ohi = clopper_pearson_ci(k_osc, n)
            rlo, rhi = clopper_pearson_ci(k_res, n)
            extra = {
                "M2_vs_M1_k": int((grp["dlnz_M1_M2"] <= -5.0).sum()),
                "osc_M2_vs_M4_k": k_osc, "osc_M2_vs_M4_rate": k_osc / n, "osc_ci95_lo": olo, "osc_ci95_hi": ohi,
                "Q_resolved_k": k_res, "Q_resolved_rate": k_res / n, "Q_res_ci95_lo": rlo, "Q_res_ci95_hi": rhi,
            }
        else:
            k_val = int((grp["dlnz_M2_M4"] >= 5.0).sum())
            metric = "false_oscillation_dlnZ_M2_M4_ge_5"
            extra = {"aperiodic_M4_win_k": int((grp["dlnz_M2_M4"] <= -5.0).sum())}
        lo, hi = clopper_pearson_ci(k_val, n)
        r = {
            "subregime": sub,
            "window": "POOLED",
            "n": n,
            "metric": metric,
            "k": k_val,
            "rate": k_val / n,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "dlnz_M1_M2_med": float(grp["dlnz_M1_M2"].median()) if grp["dlnz_M1_M2"].notna().any() else np.nan,
            "dlnz_M1_M2_min": float(grp["dlnz_M1_M2"].min()) if grp["dlnz_M1_M2"].notna().any() else np.nan,
            "dlnz_M1_M2_max": float(grp["dlnz_M1_M2"].max()) if grp["dlnz_M1_M2"].notna().any() else np.nan,
            "dlnz_M2_M4_med": float(grp["dlnz_M2_M4"].median()) if grp["dlnz_M2_M4"].notna().any() else np.nan,
            "dlnz_M2_M4_max": float(grp["dlnz_M2_M4"].max()) if grp["dlnz_M2_M4"].notna().any() else np.nan,
            "Q50_med": float(grp["Q_50"].median()) if grp["Q_50"].notna().any() else np.nan,
            "min_ess": float(grp["min_ess"].min()),
            "n_hit_maxcall": int(grp["hit_maxcall"].sum()),
        }
        r.update(extra)
        sum_rows.append(r)

    return pd.DataFrame(sum_rows)


def build_all_batches():
    # Split into 3-rep / 5-rep chunks for fine-grained cloud matrix sharding
    specs = [
        ("low_amp_M1_a", {"kind": "low_amp_M1", "n_rep": 5, "rep_offset": 0}),
        ("low_amp_M1_b", {"kind": "low_amp_M1", "n_rep": 5, "rep_offset": 5}),
        ("low_amp_M1_c", {"kind": "low_amp_M1", "n_rep": 5, "rep_offset": 10}),
        ("low_amp_M2_Q2_a", {"kind": "low_amp_M2", "Q_true": 2.0, "n_rep": 5, "rep_offset": 0}),
        ("low_amp_M2_Q2_b", {"kind": "low_amp_M2", "Q_true": 2.0, "n_rep": 5, "rep_offset": 5}),
        ("low_amp_M2_Q2_c", {"kind": "low_amp_M2", "Q_true": 2.0, "n_rep": 5, "rep_offset": 10}),
        ("low_amp_M2_Q5_a", {"kind": "low_amp_M2", "Q_true": 5.0, "n_rep": 5, "rep_offset": 0}),
        ("low_amp_M2_Q5_b", {"kind": "low_amp_M2", "Q_true": 5.0, "n_rep": 5, "rep_offset": 5}),
        ("low_amp_M2_Q5_c", {"kind": "low_amp_M2", "Q_true": 5.0, "n_rep": 5, "rep_offset": 10}),
        ("ratio_102_M1_a", {"kind": "ratio_M1", "ratio": 1.02, "n_rep": 5, "rep_offset": 0}),
        ("ratio_102_M1_b", {"kind": "ratio_M1", "ratio": 1.02, "n_rep": 5, "rep_offset": 5}),
        ("ratio_102_M2_a", {"kind": "ratio_M2", "ratio": 1.02, "n_rep": 5, "rep_offset": 0}),
        ("ratio_102_M2_b", {"kind": "ratio_M2", "ratio": 1.02, "n_rep": 5, "rep_offset": 5}),
        ("ratio_112_M1_a", {"kind": "ratio_M1", "ratio": 1.12, "n_rep": 5, "rep_offset": 0}),
        ("ratio_112_M1_b", {"kind": "ratio_M1", "ratio": 1.12, "n_rep": 5, "rep_offset": 5}),
        ("ratio_112_M2_a", {"kind": "ratio_M2", "ratio": 1.12, "n_rep": 5, "rep_offset": 0}),
        ("ratio_112_M2_b", {"kind": "ratio_M2", "ratio": 1.12, "n_rep": 5, "rep_offset": 5}),
        ("outliers_4sig_a", {"kind": "outliers_4sig", "n_rep": 5, "rep_offset": 0}),
        ("outliers_4sig_b", {"kind": "outliers_4sig", "n_rep": 5, "rep_offset": 5}),
        ("outliers_4sig_c", {"kind": "outliers_4sig", "n_rep": 5, "rep_offset": 10}),
        ("aperiodic_ou_a", {"kind": "aperiodic_ou", "n_rep": 5, "rep_offset": 0}),
        ("aperiodic_ou_b", {"kind": "aperiodic_ou", "n_rep": 5, "rep_offset": 5}),
        ("aperiodic_ou_c", {"kind": "aperiodic_ou", "n_rep": 5, "rep_offset": 10}),
        ("aperiodic_q035_a", {"kind": "aperiodic_sho_overdamped", "n_rep": 5, "rep_offset": 0}),
        ("aperiodic_q035_b", {"kind": "aperiodic_sho_overdamped", "n_rep": 5, "rep_offset": 5}),
        ("aperiodic_q035_c", {"kind": "aperiodic_sho_overdamped", "n_rep": 5, "rep_offset": 10}),
        ("harm_cubic_a", {"kind": "harmonic_cubic_trend", "n_rep": 5, "rep_offset": 0}),
        ("harm_cubic_b", {"kind": "harmonic_cubic_trend", "n_rep": 5, "rep_offset": 5}),
        ("harm_cubic_c", {"kind": "harmonic_cubic_trend", "n_rep": 5, "rep_offset": 10}),
    ]
    windows = [
        ("IRAS07134+1005", "IRAS 07134+1005"),
        ("IRAS04296+3429", "IRAS 04296+3429"),
    ]
    lc_map = {}
    for w_canon, _ in windows:
        raw_df = pd.read_parquet(DELIV_DIR / "prepared" / "cool_lcs" / f"{w_canon}.parquet")
        lc_map[w_canon] = P37._restrict_window_top2_bands(P37.clean_and_detrend(raw_df, mode="linear"))

    tasks = []
    # Group by window so modulo sharding (for any even num_shards) distributes both windows evenly
    for w_idx, (w_canon, w_name) in enumerate(windows):
        for s_idx, (tag, spec) in enumerate(specs):
            bid = f"{w_canon}__{tag}"
            seed_int = P37.CONFIG["seed"] + 6000 + w_idx * 1000 + s_idx * 37
            tasks.append((bid, w_canon, w_name, lc_map[w_canon], spec, seed_int))
    return tasks


def assemble_outputs(all_rows, total_cpu_s=None, wall_s=None, n_workers=None):
    df_all = pd.DataFrame(all_rows).sort_values(["regime", "subregime", "window", "rep_idx"]).reset_index(drop=True)
    out_csv = OUT_DIR / "expanded_calibration.csv"
    df_all.to_csv(out_csv, index=False)

    df_sum = summarize_clopper_pearson(df_all)
    sum_csv = OUT_DIR / "expanded_calibration_summary.csv"
    df_sum.to_csv(sum_csv, index=False)

    runtime_info = {
        "n_rows": len(df_all),
        "wall_time_s": wall_s,
        "total_worker_cpu_s": total_cpu_s,
        "n_workers": n_workers,
    }
    (OUT_DIR / "audit3_runtime.json").write_text(json.dumps(runtime_info, indent=2), encoding="utf-8")
    print(f"[AUDIT 3 ASSEMBLED] {len(df_all)} rows -> {out_csv}", flush=True)
    print(df_sum[df_sum["window"] == "POOLED"][["subregime", "n", "metric", "k", "rate", "ci95_lo", "ci95_hi", "min_ess", "n_hit_maxcall"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()

    if args.assemble:
        ckpts = sorted(CKPT_DIR.glob("*.json"))
        if len(ckpts) != 58:
            raise RuntimeError(f"Expected 58 batch checkpoints in {CKPT_DIR}, found {len(ckpts)}")
        all_rows, total_cpu_s = [], 0.0
        for p in ckpts:
            obj = json.loads(p.read_text(encoding="utf-8"))
            all_rows.extend(obj["rows"])
            total_cpu_s += float(obj.get("elapsed_s", 0.0))
        assemble_outputs(all_rows, total_cpu_s=total_cpu_s)
        return

    t0 = time.time()
    all_tasks = build_all_batches()
    shard_tasks = [tsk for i, tsk in enumerate(all_tasks) if (i % args.num_shards) == args.shard_idx]
    n_workers = args.workers if args.workers > 0 else min(6, max(1, len(shard_tasks)), os.cpu_count() or 4)
    print(f"[AUDIT 3] Shard {args.shard_idx}/{args.num_shards}: {len(shard_tasks)} batches across {n_workers} workers...", flush=True)

    all_rows, total_cpu_s = [], 0.0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_batch_task, tsk) for tsk in shard_tasks]
        for fut in as_completed(futs):
            res = fut.result()
            all_rows.extend(res["rows"])
            total_cpu_s += res["elapsed_s"]

    wall_s = time.time() - t0
    if args.num_shards == 1:
        assemble_outputs(all_rows, total_cpu_s=total_cpu_s, wall_s=wall_s, n_workers=n_workers)
    print(f"[AUDIT 3 SHARD {args.shard_idx} DONE] {len(all_rows)} rows | wall={wall_s/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
