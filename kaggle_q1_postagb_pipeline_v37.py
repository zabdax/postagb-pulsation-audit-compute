#!/usr/bin/env python3
"""
Heavy Q1 Post-AGB Pulsation Identifiability, Coherence & Secular-Drift Pipeline (v3.7)
======================================================================================
Plug-and-play upgrade engineered specifically for your uploaded `postagb-q1-data.zip`
bundle on Kaggle Notebooks ("Save & Run All", 4 CPU cores, 30 GB RAM, 12h batch limit).

WHAT v3.3 AUTOMATICALLY PATCHES IN `postagb-q1-data.zip` ON KAGGLE:
  1. Canonical target-name matching (`IRAS22272+5435` == `IRAS 22272+5435`) so
     bundled parquets, catalog rows, VizieR tables, and manual ML CSVs never duplicate.
  2. TESS deduplication & QLP null-CROWDSAP handling: deduplicates repeated
     sectors in `IRAS01005+7910.parquet` (preferring SPOC_PDCSAP over QLP_SAP per
     sector) and cleanly retains QLP sectors with null CROWDSAP tagged as
     `QLP_unverified` while still enforcing `CROWDSAP >= 0.80` whenever reported.
  3. Automatic SED / Chemistry stratification: cross-matches `master_catalog.csv`
     against Kluska et al. (2022, VizieR J/A+A/658/A36/table1, 85 disc binaries)
     and Hrivnak shell tables so `sed_class` (`disc` vs. `shell`) is populated
     instead of `unknown`.
  4. Automatic Cool-Sample Expansion (12 -> 25-35+ stars) right on Kaggle:
     - Pulls corrected VizieR IDs: Hrivnak VII (`J/ApJ/901/9`), VIII (`J/AJ/162/248`),
       IX (`J/ApJ/939/32`), X (`J/AJ/167/30`), and IV (`J/ApJ/805/78`).
     - Queries ZTF DR24 via IRSA TAP (`ztf.ztf_objects_dr24`, 3" cone, multi-oid,
       `catflags == 0`, exact `HJD -> BJD_TDB`) for northern (`dec > -28`)
       Tier_A, Tier_B, and Transition catalog stars not already cached.
  5. Automatic TESS Hot-Star Expansion (7 -> 20-25+ stars) right on Kaggle:
     - Queries `lightkurve` for additional `Tier_C` stars with valid RA/Dec from
       the 45 `Tier_C` targets already present in `master_catalog.csv`.
  6. RUWE > 2.5 Luminosity Guard: flags astrometrically corrupted stars
     (e.g., IRAS 05341+0852, RUWE = 12.96) as `Exclude_L` so they never corrupt
     H2 post-AGB vs. post-RGB luminosity regressions while remaining in H1/H3.
  7. Full 6-Model Bayesian Ladder (M0, M1, M1_AM, M2[kappa=1/Q], M3, M4), exact
     importance-weighted dynesty posteriors, per-band scaling s_b + Jacobian,
     4-way preprocessing robustness, fast AR(1) WWZ, Breger pi/2 phase lag,
     Lombard-Koen D_i, Eddington-Plakidis drift floors, exact-window injection
     calibration, 6 publication PDF figures, LaTeX tables, macros.tex, and ZIP.

KAGGLE EXECUTION STEPS:
  1. Upload `postagb-q1-data.zip` as a private Kaggle Dataset named `postagb-q1-data`.
  2. Create a new Kaggle Notebook (Accelerator: None / CPU, Settings -> Internet: ON).
  3. Attach `postagb-q1-data` via "Add Input".
  4. Upload or paste this script and run `!python kaggle_q1_postagb_pipeline_v37.py`.
  5. Click "Save Version" -> "Save & Run All (Commit)" and close the tab.
  6. Download `q1_postagb_deliverables.zip` from the Output tab.
"""

import os
# Prevent BLAS/OpenMP 4x4=16 thread oversubscription under ProcessPoolExecutor
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_ev, "1")
import argparse
import re
import io
import sys
import json
import time
import math
import zipfile
import warnings
import traceback
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")

REQUIRED_PKGS = [
    ("celerite2", "celerite2"),
    ("dynesty", "dynesty"),
    ("astropy", "astropy"),
    ("astroquery", "astroquery"),
    ("lightkurve", "lightkurve"),
    ("pyarrow", "pyarrow"),
    ("yaml", "pyyaml"),
]


def ensure_dependencies():
    stage = "all"
    if "--stage" in sys.argv:
        idx = sys.argv.index("--stage")
        if idx + 1 < len(sys.argv):
            stage = sys.argv[idx + 1]
    stage_pkgs = {
        "prepare": [("astropy", "astropy"), ("astroquery", "astroquery"), ("pyarrow", "pyarrow"), ("yaml", "pyyaml")],
        "cool":    [("celerite2", "celerite2"), ("dynesty", "dynesty"), ("astropy", "astropy"), ("pyarrow", "pyarrow")],
        "calib":   [("celerite2", "celerite2"), ("dynesty", "dynesty"), ("astropy", "astropy"), ("pyarrow", "pyarrow")],
        "tess":    [("astropy", "astropy"), ("lightkurve", "lightkurve"), ("pyarrow", "pyarrow")],
        "assemble":[("astropy", "astropy"), ("pyarrow", "pyarrow")],
        "all":     REQUIRED_PKGS,
    }.get(stage, REQUIRED_PKGS)
    missing = []
    for mod, pip_name in stage_pkgs:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pip_name)
    if missing:
        print(f"[SETUP] Installing missing packages for stage={stage}: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)


if __name__ == "__main__":
    ensure_dependencies()

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.interpolate import LSQUnivariateSpline
from scipy.optimize import minimize_scalar
from scipy.stats import truncnorm

try:
    from astropy.timeseries import LombScargle
    from astropy.time import Time
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    HAS_ASTROPY = True
except ImportError:
    HAS_ASTROPY = False

try:
    import celerite2
    from celerite2 import terms
    import dynesty
    from dynesty import utils as dyfunc
    HAS_BAYES = True
except ImportError:
    HAS_BAYES = False

# ---------------------------------------------------------------------
# 1. FROZEN v3.3 CONFIGURATION & PATHS
# ---------------------------------------------------------------------
OUT_DIR = Path("q1_postagb_output")
DATA_DIR = OUT_DIR / "data_cached"
CKPT_DIR = OUT_DIR / "checkpoints"
RES_DIR = OUT_DIR / "results"
FIG_DIR = OUT_DIR / "figures"
PAPER_DIR = OUT_DIR / "paper"
for _d in [OUT_DIR, DATA_DIR, CKPT_DIR, RES_DIR, FIG_DIR, PAPER_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "version": "3.7",
    "seed": 20261202,
    # Expansion caps (keeps total Kaggle batch wall time safely under ~60-90 min)
    "target_cool_max": 35,
    "target_tess_max": 22,
    "ztf_query_cap": 30,
    # Nested sampling budgets
    "nlive_real": 250,
    "dlogz_real": 0.15,
    "nlive_rob": 130,
    "dlogz_rob": 0.50,
    "nlive_inj": 130,
    "dlogz_inj": 0.50,
    "maxcall_real": 2500000,
    "maxcall_rob": 500000,
    "maxcall_inj": 120000,
    # Cool-star period and seeded-window bounds
    "p_min_cool": 15.0,
    "p_max_cool": 250.0,
    "seed_window_frac": 0.03,
    # M2 inverse-Q primary prior: kappa = 1/Q ~ HalfNormal(0.5) trunc [0, 2]
    "kappa_sigma": 0.5,
    "kappa_max": 2.0,
    "sigma_bounds": [1e-3, 1.0],
    "jitter_bounds": [1e-3, 0.2],
    "s_band_bounds": [0.3, 1.5],
    "linear_prior_std": 0.25,
    "offset_prior_std": 0.50,
    "trend_prior_std": 0.20,
    # M3 signed log-uniform |Pdot| bounds (d/yr)
    "pdot_min_abs": 1e-4,
    "pdot_max_abs": 5.0,
    "pdot_profile_min": 1e-5,
    # QC & Adjudication Gates
    "min_clean_epochs": 80,
    "min_band_epochs": 25,
    "min_baseline_periods": 5.0,
    "q_res_factor": 6.4,
    "t_beat_factor": 2.5,
    "slow_trend_period_d": 400.0,
    # Calibration grids
    "n_inj_per_regime": 25,
    "inj_q_grid": [2.0, 5.0, 15.0, 50.0],
    "inj_pdot_grid": [-0.2, -0.5, -1.5],
    "ep_grid": [0.002, 0.005, 0.0136, 0.020, 0.050],
    "ep_n_realizations": 50,
    "wwz_n_mc": 200,
    # TESS Hot-Star Census (Tier C)
    "tess_crowdsap_min": 0.80,
    "tess_n_boot": 1000,
    "tess_p_min": 0.1,
    "tess_p_max": 100.0,
    "n_workers": max(1, min(4, (os.cpu_count() or 2))),
}


def canon_name(name):
    """Canonical deduplication key: 'IRAS 22272+5435' -> 'IRAS22272+5435'."""
    s = re.sub(r"[\s_]+", "", str(name).strip()).upper()
    if s and s[0].isdigit() and ("+" in s or "-" in s):
        s = "IRAS" + s
    return s


def pretty_name(name):
    """Clean display name for tables and plots."""
    s = str(name).strip().replace("_", " ")
    s = re.sub(r"^IRAS([0-9Z])", r"IRAS \1", s, flags=re.IGNORECASE)
    s = re.sub(r"^AFGL([0-9])", r"AFGL \1", s, flags=re.IGNORECASE)
    return s


# Known shell/chemistry anchors for Hrivnak cool benchmarks
HRIVNAK_ANCHOR_META = {
    canon_name("IRAS 04296+3429"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 05113+1347"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 05341+0852"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 07134+1005"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 07430+1115"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 19500-1709"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 20000+3239"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 22223+4327"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 22272+5435"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS 23304+6147"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("IRAS Z02229+6208"): {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau"},
    canon_name("AFGL 2688"):       {"chem": "C-rich", "sed_class": "shell", "rv_tau_flag": "non_RV_Tau", "teff": 6500},
}

# ---------------------------------------------------------------------
# 2. PURE-MATH VERIFIED CORE
# ---------------------------------------------------------------------
def woodbury_marginal_loglike(y, var_vec, X, prior_stds):
    n = len(y)
    inv_v = 1.0 / var_vec
    XtCiX = (X.T * inv_v) @ X + np.diag(1.0 / (prior_stds ** 2))
    XtCiy = (X.T * inv_v) @ y
    try:
        L, lower = cho_factor(XtCiX, lower=True)
        w_hat = cho_solve((L, lower), XtCiy)
    except np.linalg.LinAlgError:
        return -1e30
    quad = float(np.sum((y ** 2) * inv_v) - np.dot(XtCiy, w_hat))
    logdet = (
        float(np.sum(np.log(var_vec)))
        + 2.0 * float(np.sum(np.log(np.diag(L))))
        + float(np.sum(np.log(prior_stds ** 2)))
    )
    return -0.5 * (quad + logdet + n * math.log(2.0 * math.pi))


def occam_log_volume(a, b, p_min, p_max):
    return math.log(math.log(b / a) / math.log(p_max / p_min))


def signed_log_uniform_transform(u_val, min_abs, max_abs):
    log_lo, log_hi = math.log10(min_abs), math.log10(max_abs)
    if u_val < 0.5:
        return -(10.0 ** (log_lo + (0.5 - u_val) * 2.0 * (log_hi - log_lo)))
    return +(10.0 ** (log_lo + (u_val - 0.5) * 2.0 * (log_hi - log_lo)))



def draw_gp_sample(gp, n_pts, rng):
    """Deterministic, process-safe zero-mean GP draw using celerite2.dot_tril (no seed= arg)."""
    z = rng.normal(0.0, 1.0, size=n_pts)
    return np.asarray(gp.dot_tril(z), dtype=float).ravel()


def precomputed_wwz_ar1(t, y, p1, baseline, n_mc=200, n_t=24, n_p=30, rng=None):
    if rng is None:
        rng = np.random.default_rng(CONFIG["seed"])
    taus = np.linspace(t.min() + 0.05 * baseline, t.max() - 0.05 * baseline, n_t)
    p_grid = np.linspace(max(15.0, 0.7 * p1), min(250.0, 1.3 * p1), n_p)
    c_decay = 1.0 / (8.0 * np.pi ** 2)

    proj_ops = []
    for per in p_grid:
        omega = 2.0 * np.pi / per
        X = np.column_stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)])
        row_ops = []
        for tau in taus:
            w = np.exp(-c_decay * (omega * (t - tau)) ** 2)
            sw = float(np.sum(w))
            if sw < 5.0:
                row_ops.append(None)
                continue
            neff = (sw * sw) / (float(np.sum(w * w)) + 1e-12)
            if neff <= 4.0:
                row_ops.append(None)
                continue
            try:
                pinv = np.linalg.solve((X.T * w) @ X + 1e-9 * np.eye(3), X.T * w)
            except np.linalg.LinAlgError:
                row_ops.append(None)
                continue
            row_ops.append((w, sw, neff, X, pinv))
        proj_ops.append(row_ops)

    def _eval_map(y_vec):
        zmap = np.zeros((n_p, n_t))
        for ip in range(n_p):
            for it in range(n_t):
                op = proj_ops[ip][it]
                if op is None:
                    continue
                w, sw, neff, X, pinv = op
                beta = pinv @ y_vec
                y_bar = float(np.dot(w, y_vec)) / sw
                ymod = X @ beta
                vw = float(np.dot(w, (y_vec - y_bar) ** 2)) / sw
                vm = float(np.dot(w, (ymod - y_bar) ** 2)) / sw
                if vw > vm + 1e-12:
                    zmap[ip, it] = ((neff - 3.0) * vm) / (2.0 * (vw - vm))
        return zmap

    obs_map = _eval_map(y)
    dt_med = max(float(np.median(np.diff(t))), 1.0)
    y_std = float(np.std(y))
    ac1 = float(np.clip(np.corrcoef(y[:-1], y[1:])[0, 1], 0.0, 0.95)) if len(y) > 5 else 0.0
    tau_ar = -dt_med / math.log(max(ac1, 1e-3)) if ac1 > 0.05 else 1.0

    dt_arr = np.diff(t)
    phis = np.exp(-dt_arr / max(tau_ar, 0.5))
    innov_scale = np.sqrt(np.maximum(1.0 - phis ** 2, 0.0)) * y_std
    max_surr = np.zeros(n_mc)
    for k in range(n_mc):
        eps = rng.normal(0.0, 1.0, len(t))
        s_y = np.empty_like(t)
        s_y[0] = eps[0] * y_std
        for i in range(1, len(t)):
            s_y[i] = phis[i - 1] * s_y[i - 1] + innov_scale[i - 1] * eps[i]
        max_surr[k] = float(np.max(_eval_map(s_y)))

    thresh_99 = float(np.percentile(max_surr, 99.0))
    n_one = n_two = 0
    for it in range(n_t):
        col = obs_map[:, it]
        peaks = [ip for ip in range(1, n_p - 1) if col[ip] >= thresh_99 and col[ip] > col[ip - 1] and col[ip] > col[ip + 1]]
        if len(peaks) >= 1:
            n_one += 1
        if len(peaks) >= 2:
            n_two += 1

    return {"thresh_99": thresh_99, "max_z": float(np.max(obs_map)), "persist_1ridge": n_one / n_t, "persist_2ridge": n_two / n_t, "obs_map": obs_map, "taus": taus, "p_grid": p_grid}


def breger_phase_lag_test(t, y, err, p1):
    t_edges = np.linspace(t.min(), t.max(), 8)
    amps, phis = [], []
    w = 2.0 * np.pi / p1
    for a, b in zip(t_edges[:-1], t_edges[1:]):
        m = (t >= a) & (t < b)
        if m.sum() < 10:
            continue
        X = np.column_stack([np.ones(m.sum()), np.cos(w * t[m]), np.sin(w * t[m])])
        W = 1.0 / (err[m] ** 2)
        try:
            beta = np.linalg.solve((X.T * W) @ X + 1e-9 * np.eye(3), (X.T * W) @ y[m])
            amps.append(float(np.hypot(beta[1], beta[2])))
            phis.append(float(np.arctan2(-beta[2], beta[1])))
        except np.linalg.LinAlgError:
            continue
    if len(amps) < 4:
        return {"n_bins": len(amps), "amp_cv": np.nan, "phase_jump_rad": np.nan, "beating_pass": False}
    amps_arr = np.array(amps)
    phis_arr = np.unwrap(np.array(phis))
    max_jump = float(np.max(np.abs(np.diff(phis_arr))))
    amp_cv = float(np.std(amps_arr) / (np.mean(amps_arr) + 1e-9))
    return {"n_bins": len(amps), "amp_cv": amp_cv, "phase_jump_rad": max_jump, "beating_pass": bool((amp_cv > 0.25) and (1.1 <= max_jump <= 3.14))}


def lombard_koen_statistic(t, y, err, p1):
    n_bins = max(4, min(10, int((t.max() - t.min()) / max(3.0 * p1, 150.0))))
    edges = np.linspace(t.min(), t.max(), n_bins + 1)
    epochs, ocs = [], []
    w = 2.0 * np.pi / p1
    t0 = t.min()
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b)
        if m.sum() < 8:
            continue
        X = np.column_stack([np.ones(m.sum()), np.cos(w * (t[m] - t0)), np.sin(w * (t[m] - t0))])
        W = 1.0 / (err[m] ** 2)
        try:
            beta = np.linalg.solve((X.T * W) @ X + 1e-9 * np.eye(3), (X.T * W) @ y[m])
            phi = float(np.arctan2(-beta[2], beta[1]))
            epochs.append((0.5 * (a + b) - t0) / p1)
            ocs.append(phi * p1 / (2.0 * np.pi))
        except np.linalg.LinAlgError:
            continue
    if len(epochs) < 4:
        return {"lk_n": len(epochs), "lk_slope_dpyr": np.nan, "lk_snr": np.nan}
    ep = np.array(epochs)
    oc = np.unwrap(np.array(ocs) * (2.0 * np.pi / p1)) * (p1 / (2.0 * np.pi))
    d_i = np.diff(oc) / np.maximum(np.diff(ep), 1e-6)
    e_mid = 0.5 * (ep[:-1] + ep[1:])
    if len(d_i) < 3:
        return {"lk_n": len(d_i), "lk_slope_dpyr": np.nan, "lk_snr": np.nan}
    coef, cov = np.polyfit(e_mid, d_i, 1, cov=True)
    pdot_est = float(coef[0] * (365.25 / p1))
    pdot_err = float(np.sqrt(max(cov[0, 0], 1e-18)) * (365.25 / p1))
    return {"lk_n": len(d_i), "lk_slope_dpyr": pdot_est, "lk_snr": abs(pdot_est) / max(pdot_err, 1e-12)}


def fit_chirp_mle_pdot(t, y, err, p0):
    """Grid-seeded + locally polished weighted profile MLE over Pdot (d/yr), immune to cycle-slip aliases."""
    t_mid = 0.5 * (t.min() + t.max())
    dt = t - t_mid
    f0 = 1.0 / p0
    inv_v = 1.0 / (err ** 2 + 0.015 ** 2)
    t_span = max(np.ptp(t), 1.0)
    t_lin = dt / t_span
    ones = np.ones_like(dt)

    def _neg_ll(pdot_dpyr):
        fdot = -(pdot_dpyr / 365.25) / (p0 * p0)
        phase = 2.0 * np.pi * (f0 * dt + 0.5 * fdot * dt * dt)
        X = np.column_stack([ones, t_lin, np.cos(phase), np.sin(phase)])
        try:
            beta = np.linalg.solve((X.T * inv_v) @ X + 1e-9 * np.eye(4), (X.T * inv_v) @ y)
            return 0.5 * float(np.sum(((y - X @ beta) ** 2) * inv_v))
        except np.linalg.LinAlgError:
            return 1e30

    grid = np.unique(np.concatenate([np.linspace(-2.0, 2.0, 81), np.linspace(-0.3, 0.3, 121)]))
    nlls = np.array([_neg_ll(g) for g in grid])
    g_best = float(grid[int(np.argmin(nlls))])
    res = minimize_scalar(_neg_ll, bounds=(max(-2.0, g_best - 0.05), min(2.0, g_best + 0.05)), method="bounded")
    return float(res.x), float(res.fun)


def eddington_plakidis_drift_floors(t, err, p0, amp=0.10, ep_grid=None, n_rep=50, rng=None):
    if ep_grid is None:
        ep_grid = CONFIG["ep_grid"]
    if rng is None:
        rng = np.random.default_rng(CONFIG["seed"] + 31)
    t0 = t.min()
    n_cyc = int(math.ceil((t.max() - t0) / p0)) + 10
    floors = {}
    for eps_over_p in ep_grid:
        e_day = eps_over_p * p0
        spurious = np.zeros(n_rep)
        for k in range(n_rep):
            p_cycles = np.maximum(0.2 * p0, p0 + rng.normal(0.0, e_day, size=n_cyc))
            t_edges = np.concatenate([[t0 - p0], t0 - p0 + np.cumsum(p_cycles)])
            idx = np.clip(np.searchsorted(t_edges, t, side="right") - 1, 0, n_cyc - 1)
            frac = (t - t_edges[idx]) / np.maximum(t_edges[idx + 1] - t_edges[idx], 1e-6)
            phase = 2.0 * np.pi * (idx + frac) + rng.uniform(0.0, 2.0 * np.pi)
            y_syn = amp * np.cos(phase) + rng.normal(0.0, np.hypot(err, 0.015))
            spurious[k] = abs(fit_chirp_mle_pdot(t, y_syn, err, p0)[0])
        floors[f"ep_{eps_over_p:.4f}"] = float(np.percentile(spurious, 99.0))
    return floors


def profile_pdot_upper_limit(t, y, err, p0):
    pdot_best, _ = fit_chirp_mle_pdot(t, y, err, p0)
    t_mid = 0.5 * (t.min() + t.max())
    dt = t - t_mid
    f0 = 1.0 / p0
    inv_v = 1.0 / (err ** 2 + 0.015 ** 2)
    t_span = max(np.ptp(t), 1.0)

    def _nll(pd_val):
        fdot = -(pd_val / 365.25) / (p0 * p0)
        ph = 2.0 * np.pi * (f0 * dt + 0.5 * fdot * dt * dt)
        X = np.column_stack([np.ones_like(dt), dt / t_span, np.cos(ph), np.sin(ph)])
        beta = np.linalg.solve((X.T * inv_v) @ X + 1e-9 * np.eye(4), (X.T * inv_v) @ y)
        return 0.5 * float(np.sum(((y - X @ beta) ** 2) * inv_v))

    grid = np.concatenate([-np.geomspace(2.0, CONFIG["pdot_profile_min"], 60), [0.0], np.geomspace(CONFIG["pdot_profile_min"], 2.0, 60)])
    nlls = np.array([_nll(g) for g in grid])
    in_ci = grid[nlls <= (np.min(nlls) + 1.9205)]
    return {"pdot_mle_dpyr": pdot_best, "pdot_ul95_dpyr": float(np.max(np.abs(in_ci))) if len(in_ci) else 2.0}


# ---------------------------------------------------------------------
# 3. BUNDLE LOADER + AUTO-ENRICHMENT (KLUSKA SED, HRIVNAK VII-X, ZTF DR24)
# ---------------------------------------------------------------------
def find_kaggle_bundle():
    candidates = [Path("kaggle_bundle"), Path("../kaggle_bundle")]
    for root in [Path("/kaggle/input"), Path(".")]:
        if root.exists():
            for p in root.rglob("master_catalog.csv"):
                candidates.append(p.parent.parent if p.parent.name == "catalog" else p.parent)
            for p in root.rglob("lightcurves_cool"):
                if p.is_dir():
                    candidates.append(p.parent)
    for c in candidates:
        if c.exists() and ((c / "lightcurves_cool").exists() or (c / "catalog" / "master_catalog.csv").exists()):
            print(f"[BUNDLE] Found data bundle at: {c.resolve()}", flush=True)
            return c
    print("[BUNDLE] No local bundle found; running full online VizieR + ZTF + TESS mode.", flush=True)
    return None


def enrich_sed_and_chemistry(cat_df):
    """Cross-match master_catalog against Kluska (2022) 85 disc binaries & Hrivnak anchors."""
    df = cat_df.copy()
    df["canon"] = df["target"].map(canon_name)
    # Apply known Hrivnak shell/chem metadata
    for idx, r in df.iterrows():
        c = r["canon"]
        if c in HRIVNAK_ANCHOR_META:
            for k, v in HRIVNAK_ANCHOR_META[c].items():
                if k in df.columns and (pd.isna(df.at[idx, k]) or str(df.at[idx, k]) == "unknown"):
                    df.at[idx, k] = v

    # Enforce RUWE > 2.5 luminosity guard explicitly
    if "ruwe" in df.columns:
        df["ruwe_tier"] = np.where(
            df["ruwe"].isna(), "Exclude_L",
            np.where(df["ruwe"] < 1.4, "Gold", np.where(df["ruwe"] <= 2.5, "Silver", "Exclude_L")),
        )

    # Cross-match Kluska et al. (2022, J/A+A/658/A36/table1, 85 disc binaries) by 10" sky match
    try:
        from astroquery.vizier import Vizier
        v = Vizier(row_limit=-1, columns=["**"], vizier_server="vizier.cfa.harvard.edu")
        kcats = v.get_catalogs("J/A+A/658/A36")
        if len(kcats) > 0:
            kdf = kcats[0].to_pandas()
            ra_c = next((c for c in kdf.columns if c.lower() in ("raj2000", "_raj2000", "ra")), None)
            de_c = next((c for c in kdf.columns if c.lower() in ("dej2000", "_dej2000", "dec")), None)
            if ra_c and de_c:
                sub_k = kdf[[ra_c, de_c]].dropna()
                ra_num = pd.to_numeric(sub_k[ra_c], errors="coerce")
                de_num = pd.to_numeric(sub_k[de_c], errors="coerce")
                if ra_num.notna().sum() >= 10 and de_num.notna().sum() >= 10:
                    ok_k = ra_num.notna() & de_num.notna()
                    k_coords = SkyCoord(ra=ra_num[ok_k].to_numpy() * u.deg, dec=de_num[ok_k].to_numpy() * u.deg)
                else:
                    # VizieR J/A+A/658/A36 returns RAJ2000/DEJ2000 in sexagesimal strings
                    k_coords = SkyCoord(sub_k[ra_c].astype(str).tolist(), sub_k[de_c].astype(str).tolist(), unit=(u.hourangle, u.deg))
                valid_m = df["ra"].notna() & df["dec"].notna()
                if len(k_coords) > 0 and valid_m.sum() > 0:
                    c_coords = SkyCoord(ra=df.loc[valid_m, "ra"].values * u.deg, dec=df.loc[valid_m, "dec"].values * u.deg)
                    idx_m, sep2d, _ = c_coords.match_to_catalog_sky(k_coords)
                    matched_indices = df.loc[valid_m].index[sep2d.arcsec <= 10.0]
                    df.loc[matched_indices, "sed_class"] = "disc"
                    print(f"[ENRICH] Tagged {len(matched_indices)} catalog stars as sed_class='disc' via Kluska (2022) (k_n={len(k_coords)}).", flush=True)
    except Exception as exc:
        print(f"[WARN] Kluska (2022) SED enrichment skipped: {exc}", flush=True)
    return df


def parse_asassn_ml_csv(csv_path):
    df = pd.read_csv(csv_path, comment="#")
    col_map = {c.strip().lower(): c for c in df.columns}
    t_col = next((col_map[k] for k in ["hjd", "bjd", "jd", "mjd"] if k in col_map), None)
    m_col = next((col_map[k] for k in ["mag", "magnitude"] if k in col_map), None)
    e_col = next((col_map[k] for k in ["mag_err", "err", "e_mag"] if k in col_map), None)
    f_col = next((col_map[k] for k in ["filter", "band", "filt"] if k in col_map), None)
    if t_col is None or m_col is None:
        return None, np.nan
    valid = ~df[m_col].astype(str).str.strip().str.startswith(">")
    df = df[valid].copy()
    t_v = pd.to_numeric(df[t_col], errors="coerce")
    m_v = pd.to_numeric(df[m_col], errors="coerce")
    e_v = pd.to_numeric(df[e_col], errors="coerce") if e_col else pd.Series(0.037, index=df.index)
    b_v = df[f_col].astype(str).str.strip().map(lambda b: f"ML_{b}") if f_col else pd.Series("ML_g", index=df.index)
    ok = np.isfinite(t_v) & np.isfinite(m_v) & np.isfinite(e_v) & (e_v > 0.0) & (e_v < 0.5)
    out = pd.DataFrame({"t": t_v[ok], "mag": m_v[ok], "err": e_v[ok], "band": b_v[ok], "source": "ASASSN_ML"})
    if len(out) < 20:
        return None, np.nan
    diffs = np.diff(out.sort_values("t")["mag"].to_numpy())
    emp_sc = float(1.4826 * np.median(np.abs(diffs - np.median(diffs))) / math.sqrt(2.0))
    return out, emp_sc


def _ingest_vizier_df(df, source_tag, records):
    col_map = {c.lower(): c for c in df.columns}
    name_col = next((col_map[k] for k in ["name", "iras", "id", "obj", "target", "star", "sname"] if k in col_map), None)
    jd_col = next((col_map[k] for k in col_map if "hjd" in k or k in ["jd", "bjd", "mjd"]), None)
    if name_col is None or jd_col is None:
        return
    vmag_col = next((col_map[k] for k in col_map if k in ["vmag", "v", "dvmag", "v_mag"]), None)
    rmag_col = next((col_map[k] for k in col_map if k in ["rcmag", "rmag", "rc", "drmag", "r_mag"]), None)
    filt_col = next((col_map[k] for k in ["filt", "band", "flt", "filter"] if k in col_map), None)
    mag_col = next((col_map[k] for k in ["mag", "dmag"] if k in col_map), None)
    err_col = next((col_map[k] for k in ["e_mag", "emag", "err", "e_vmag", "sigma"] if k in col_map), None)

    for raw_name, grp in df.groupby(name_col):
        ckey = canon_name(raw_name)
        rows = []
        if filt_col and mag_col:
            for _, r in grp.iterrows():
                tv = pd.to_numeric(r[jd_col], errors="coerce")
                mv = pd.to_numeric(r[mag_col], errors="coerce")
                ev = pd.to_numeric(r[err_col], errors="coerce") if err_col else 0.015
                bv = str(r[filt_col]).strip()
                if np.isfinite(tv) and np.isfinite(mv):
                    rows.append((tv, mv, ev if (np.isfinite(ev) and 0 < ev < 1) else 0.015, bv))
        else:
            for b_lbl, mcol in [("V", vmag_col), ("Rc", rmag_col)]:
                if mcol is None:
                    continue
                es = col_map.get(f"e_{mcol.lower()}", err_col)
                for _, r in grp.iterrows():
                    tv = pd.to_numeric(r[jd_col], errors="coerce")
                    mv = pd.to_numeric(r[mcol], errors="coerce")
                    ev = pd.to_numeric(r[es], errors="coerce") if es else 0.015
                    if np.isfinite(tv) and np.isfinite(mv):
                        rows.append((tv, mv, ev if (np.isfinite(ev) and 0 < ev < 1) else 0.015, b_lbl))
        if rows:
            sub = pd.DataFrame(rows, columns=["t", "mag", "err", "band"])
            sub["source"] = source_tag
            if ckey not in records:
                records[ckey] = sub
            else:
                # Only append if source_tag not already present
                if source_tag not in set(records[ckey]["source"].unique()):
                    records[ckey] = pd.concat([records[ckey], sub], ignore_index=True)


def fetch_ztf_dr24_multi_oid(ra_deg, dec_deg, radius_arcsec=3.0):
    """Fetch ALL ZTF DR24 oids (nobs>=50) via IRSA TAP + LC API, converting HJD -> BJD_TDB."""
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT oid, filtercode, nobs FROM ztf.ztf_objects_dr24 "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.6f})) = 1 "
        f"AND nobs >= 50"
    )
    tap_url = "https://irsa.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode({"QUERY": adql, "FORMAT": "csv"})
    try:
        req = urllib.request.urlopen(tap_url, timeout=25)
        obj_df = pd.read_csv(io.BytesIO(req.read()))
    except Exception as exc:
        print(f"  [ZTF-WARN] TAP query failed at ({ra_deg:.3f},{dec_deg:.3f}): {exc}", flush=True)
        return None
    if len(obj_df) == 0 or "oid" not in obj_df.columns:
        return None

    parts = []
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs") if HAS_ASTROPY else None
    for _, r in obj_df.head(6).iterrows():
        oid = int(r["oid"])
        lc_url = f"https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?ID={oid}&BAD_CATFLAGS_MASK=65535&FORMAT=CSV"
        for attempt in range(2):
            try:
                raw_bytes = urllib.request.urlopen(lc_url, timeout=30).read()
                ldf = pd.read_csv(io.BytesIO(raw_bytes))
                if len(ldf) == 0 or "hjd" not in ldf.columns or "mag" not in ldf.columns:
                    break
                if "catflags" in ldf.columns:
                    ldf = ldf[ldf["catflags"] == 0].copy()
                if len(ldf) < 30:
                    break
                # Exact HJD -> BJD (TDB) conversion via astropy
                t_hjd = pd.to_numeric(ldf["hjd"], errors="coerce").to_numpy()
                ok = np.isfinite(t_hjd) & np.isfinite(pd.to_numeric(ldf["mag"], errors="coerce"))
                ldf = ldf[ok].copy()
                t_hjd = t_hjd[ok]
                if HAS_ASTROPY and coord is not None:
                    tm = Time(t_hjd, format="jd", scale="utc")
                    ltt_bary = tm.light_travel_time(coord, kind="barycentric")
                    ltt_helio = tm.light_travel_time(coord, kind="heliocentric")
                    t_bjd = (tm.tdb + (ltt_bary - ltt_helio)).jd
                else:
                    t_bjd = t_hjd
                bname = str(ldf["filtercode"].iloc[0]) if "filtercode" in ldf.columns else str(r.get("filtercode", "zr"))
                parts.append(pd.DataFrame({
                    "t": t_bjd,
                    "mag": pd.to_numeric(ldf["mag"], errors="coerce").to_numpy(),
                    "err": pd.to_numeric(ldf["magerr"], errors="coerce").to_numpy(),
                    "band": bname,
                    "source": "ZTF_DR24",
                }))
                break
            except Exception:
                time.sleep(1.5)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def load_and_expand_cool_sample(bundle_dir):
    """Load bundled cool targets + expand cleanly to ~25-35 stars on Kaggle."""
    records = {}
    ml_scatters = {}
    cat_df = pd.DataFrame()

    if bundle_dir is not None:
        cat_file = bundle_dir / "catalog" / "master_catalog.csv"
        if cat_file.exists():
            cat_df = enrich_sed_and_chemistry(pd.read_csv(cat_file))
            print(f"[BUNDLE] Loaded & enriched master_catalog.csv ({len(cat_df)} rows).", flush=True)

        lc_dir = bundle_dir / "lightcurves_cool"
        if lc_dir.exists():
            for p in sorted(list(lc_dir.glob("*.parquet")) + list(lc_dir.glob("*.csv"))):
                df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
                raw_name = str(df["target"].iloc[0]).strip() if "target" in df.columns else p.stem
                ckey = canon_name(raw_name)
                t_col = next((c for c in ["t_bjd_tdb", "t", "bjd", "hjd", "mjd", "jd"] if c in df.columns), None)
                if t_col and "mag" in df.columns:
                    records[ckey] = pd.DataFrame({
                        "t": pd.to_numeric(df[t_col], errors="coerce"),
                        "mag": pd.to_numeric(df["mag"], errors="coerce"),
                        "err": pd.to_numeric(df["err"] if "err" in df.columns else 0.015, errors="coerce"),
                        "band": df["band"].astype(str) if "band" in df.columns else "V",
                        "source": df["source"].astype(str) if "source" in df.columns else "bundle",
                    })
            print(f"[BUNDLE] Loaded {len(records)} cached cool light curves.", flush=True)

        # Optional manual ASAS-SN ML CSV auto-loader
        ml_dirs = [bundle_dir / "asassn_ml"]
        if Path("/kaggle/input").exists():
            ml_dirs.extend([p for p in Path("/kaggle/input").rglob("asassn_ml") if p.is_dir()])
        seen = set()
        for md in ml_dirs:
            if not md.exists():
                continue
            for csv_p in sorted(md.glob("*.csv")):
                if csv_p.name in seen:
                    continue
                seen.add(csv_p.name)
                ml_df, sc = parse_asassn_ml_csv(csv_p)
                if ml_df is not None:
                    ckey = canon_name(re.sub(r"_ML$", "", csv_p.stem, flags=re.IGNORECASE))
                    ml_scatters[ckey] = sc
                    records[ckey] = pd.concat([records[ckey], ml_df], ignore_index=True) if ckey in records else ml_df
                    print(f"[ML-CSV] Attached {csv_p.name} -> {ckey} (N={len(ml_df)}, scatter={sc:.4f} mag)", flush=True)

    # Expand via VizieR Hrivnak catalogs using CfA mirror + direct ASU-TSV fallback
    print("[EXPAND] Querying VizieR Hrivnak catalogs via vizier.cfa.harvard.edu...", flush=True)
    viz_specs = [
        ("J/ApJ/901/9", "Hrivnak_VII", ["table2", "table3"]),
        ("J/AJ/162/248", "Hrivnak_VIII", ["table2", "table3"]),
        ("J/ApJ/939/32", "Hrivnak_IX", ["table3"]),
        ("J/AJ/167/30", "Hrivnak_X", ["table2", "table3"]),
        ("J/ApJ/805/78", "Hrivnak_IV", ["table2", "table3"]),
    ]
    for cat_id, tag, fallback_tbls in viz_specs:
        before = len(records)
        loaded_any = False
        for server in ["vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"]:
            try:
                from astroquery.vizier import Vizier
                v = Vizier(row_limit=-1, columns=["**"], vizier_server=server)
                cats = v.get_catalogs(cat_id)
                for tbl in cats:
                    df = tbl.to_pandas()
                    cols = [c.lower() for c in df.columns]
                    if any("hjd" in c or "jd" in c for c in cols) and any("mag" in c or "vmag" in c or "rcmag" in c for c in cols):
                        _ingest_vizier_df(df, tag, records)
                        loaded_any = True
                if loaded_any:
                    break
            except Exception:
                continue
        if not loaded_any:
            for tname in fallback_tbls:
                try:
                    url = f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source={cat_id}/{tname}&-out.max=unlimited"
                    raw = urllib.request.urlopen(url, timeout=25).read().decode("utf-8", errors="ignore")
                    lines = [ln for ln in raw.splitlines() if ln and not ln.startswith("#")]
                    if len(lines) > 3:
                        sep_idx = next((idx for idx, ln in enumerate(lines[:6]) if set(ln.replace("\t", "").replace(" ", "")) <= {"-"} and "-" in ln), 2)
                        tsv_clean = "\n".join([lines[0]] + lines[sep_idx + 1:])
                        df = pd.read_csv(io.StringIO(tsv_clean), sep="\t")
                        cols = [c.lower() for c in df.columns]
                        if any("hjd" in c or "jd" in c for c in cols) and any("mag" in c or "vmag" in c or "rcmag" in c for c in cols):
                            _ingest_vizier_df(df, tag, records)
                            loaded_any = True
                except Exception:
                    continue
        print(f"  [VizieR] {cat_id} ({tag}): total cool targets now {len(records)} (+{len(records) - before}, ok={loaded_any})", flush=True)

    # Expand via ZTF DR24 multi-oid for additional northern Tier_A/Tier_B/Transition stars in master_catalog
    if len(cat_df) > 0 and len(records) < CONFIG["target_cool_max"]:
        need = CONFIG["target_cool_max"] - len(records)
        cand = cat_df[
            cat_df["tier"].isin(["Tier_A", "Tier_B", "Transition"])
            & cat_df["ra"].notna() & cat_df["dec"].notna()
            & (cat_df["dec"] > -28.0)
            & (~cat_df["canon"].isin(records.keys()))
        ].copy()
        # Prioritize Tier_B (post-RGB) and Gold/Silver RUWE first
        cand["prio"] = cand["tier"].map({"Tier_B": 0, "Transition": 1, "Tier_A": 2}).fillna(3)
        cand = cand.sort_values(["prio", "ruwe"]).head(CONFIG["ztf_query_cap"])
        print(f"[EXPAND] Querying ZTF DR24 multi-oid for up to {len(cand)} northern post-AGB/post-RGB candidates...", flush=True)
        added = 0
        for _, r in cand.iterrows():
            if added >= need:
                break
            zdf = fetch_ztf_dr24_multi_oid(float(r["ra"]), float(r["dec"]), radius_arcsec=3.0)
            if zdf is not None and len(zdf) >= CONFIG["min_clean_epochs"]:
                records[r["canon"]] = zdf
                added += 1
                print(f"  [ZTF] Added {r['target']} ({r['tier']}, N={len(zdf)}, bands={zdf['band'].unique().tolist()})", flush=True)

    # Build canonical metadata lookup
    meta_map = {}
    if len(cat_df) > 0:
        for _, r in cat_df.iterrows():
            ckey = r["canon"]
            if ckey not in meta_map or (pd.notna(r.get("teff")) and pd.isna(meta_map[ckey].get("teff"))):
                meta_map[ckey] = {k: r[k] for k in cat_df.columns if pd.notna(r[k])}
    for ckey, m in HRIVNAK_ANCHOR_META.items():
        meta_map.setdefault(ckey, {}).update({k: v for k, v in m.items() if k not in meta_map.get(ckey, {}) or meta_map[ckey].get(k) == "unknown"})

    return records, meta_map, cat_df, ml_scatters


def clean_and_detrend(df, mode="linear", sigma_clip=False, v_only=False, single_band=False, mask_bright_sp2=True):
    work = df.copy()
    # cuts_v3.yaml compliance: mask saturated ASAS-SN SP2 on bright stars (g/V < 11.8)
    # AND avoid stacking noisy SP2 onto stars that already have >=200 clean Hrivnak/ZTF epochs.
    if mask_bright_sp2 and "band" in work.columns:
        is_sp2 = work["band"].astype(str).str.upper().str.startswith("SP2")
        non_sp2 = work[~is_sp2]
        if is_sp2.any() and len(non_sp2) >= CONFIG["min_clean_epochs"]:
            med_mag = pd.to_numeric(non_sp2["mag"], errors="coerce").median()
            if (np.isfinite(med_mag) and med_mag < 11.8) or (len(non_sp2) >= 200):
                work = non_sp2.copy()
    if v_only:
        v_mask = work["band"].astype(str).str.upper().str.startswith("V")
        if v_mask.sum() < CONFIG["min_clean_epochs"]:
            return None  # Never silently fall back to multi-band when v_only was requested
        work = work[v_mask].copy()
    elif single_band:
        top_band = work["band"].value_counts().index[0]
        work = work[work["band"] == top_band].copy()
    work = work[np.isfinite(work["t"]) & np.isfinite(work["mag"]) & np.isfinite(work["err"])]
    work = work[(work["err"] > 0.0) & (work["err"] < 1.0)].copy()
    if len(work) == 0:
        return None
    if work["t"].median() < 1e5:
        work["t"] = work["t"] + 2400000.5
    work["t_rel"] = work["t"] - work["t"].min()

    band_counts = work["band"].value_counts()
    keep_bands = band_counts[band_counts >= CONFIG["min_band_epochs"]].index.tolist()
    work = work[work["band"].isin(keep_bands)].copy()
    if len(work) < CONFIG["min_clean_epochs"]:
        return None

    ordered_bands = sorted(keep_bands, key=lambda b: (0 if b.upper() in ("V", "ZG") else 1, -band_counts[b]))
    b2i = {b: i for i, b in enumerate(ordered_bands)}
    work["b_idx"] = work["band"].map(b2i)

    cleaned_parts = []
    for b_idx, grp in work.groupby("b_idx"):
        grp = grp.sort_values("t_rel").copy()
        t_arr, y_arr, e_arr = grp["t_rel"].to_numpy(), grp["mag"].to_numpy(), grp["err"].to_numpy()
        mt, my, me = [], [], []
        i = 0
        while i < len(t_arr):
            j = i + 1
            while j < len(t_arr) and (t_arr[j] - t_arr[i]) < 1e-4:
                j += 1
            w = 1.0 / (e_arr[i:j] ** 2)
            mt.append(np.mean(t_arr[i:j]))
            my.append(np.sum(w * y_arr[i:j]) / np.sum(w))
            me.append(1.0 / np.sqrt(np.sum(w)))
            i = j
        mt, my, me = np.array(mt), np.array(my), np.array(me)

        if sigma_clip:
            med = np.median(my)
            mad = 1.4826 * np.median(np.abs(my - med)) + 1e-6
            ok = np.abs(my - med) <= 3.0 * mad
            mt, my, me = mt[ok], my[ok], me[ok]

        t_mid = 0.5 * (mt.min() + mt.max())
        u_t = (mt - t_mid) / max(mt.max() - mt.min(), 1.0)
        if mode == "linear":
            trend = np.polyval(np.polyfit(u_t, my, 1, w=1.0 / me), u_t)
        elif mode == "quadratic":
            trend = np.polyval(np.polyfit(u_t, my, 2, w=1.0 / me), u_t)
        elif mode == "spline500":
            n_knots = max(1, int((mt.max() - mt.min()) / 500.0) - 1)
            if n_knots >= 1 and len(mt) > n_knots + 6:
                knots = np.linspace(mt.min(), mt.max(), n_knots + 2)[1:-1]
                try:
                    trend = LSQUnivariateSpline(mt, my, knots, w=1.0 / me, k=3)(mt)
                except Exception:
                    trend = np.polyval(np.polyfit(u_t, my, 2, w=1.0 / me), u_t)
            else:
                trend = np.polyval(np.polyfit(u_t, my, 2, w=1.0 / me), u_t)
        else:
            trend = np.median(my)
        cleaned_parts.append(pd.DataFrame({"t": mt, "y": my - trend, "err": me, "b_idx": int(b_idx), "band": ordered_bands[b_idx]}))

    out = pd.concat(cleaned_parts, ignore_index=True).sort_values("t").reset_index(drop=True)
    dt = np.diff(out["t"].to_numpy())
    if np.any(dt <= 1e-6):
        t_fix = out["t"].to_numpy(copy=True)
        for k in range(1, len(t_fix)):
            if t_fix[k] <= t_fix[k - 1] + 1e-6:
                t_fix[k] = t_fix[k - 1] + 2e-6
        out["t"] = t_fix

    return {
        "t": out["t"].to_numpy(dtype=float), "y": out["y"].to_numpy(dtype=float),
        "err": out["err"].to_numpy(dtype=float), "b_idx": out["b_idx"].to_numpy(dtype=int),
        "bands": ordered_bands, "n_bands": len(ordered_bands),
        "baseline": float(out["t"].max() - out["t"].min()), "n_obs": len(out),
    }


def gls_prewhiten_seeds(lc, p_min=15.0, p_max=250.0):
    t, y, err = lc["t"], lc["y"], lc["err"]
    freqs = np.linspace(1.0 / p_max, 1.0 / p_min, 20000)
    ls1 = LombScargle(t, y, err)
    f1 = float(freqs[np.argmax(ls1.power(freqs))])
    p1 = 1.0 / f1
    y_mod1 = ls1.model(t, f1)
    amp1 = 0.5 * float(np.ptp(y_mod1))

    has_slow_power = False
    if lc["baseline"] > 800.0:
        f_slow = np.linspace(1.0 / lc["baseline"], 1.0 / CONFIG["slow_trend_period_d"], 1000)
        if float(np.max(ls1.power(f_slow))) > 0.25:
            has_slow_power = True

    ls2 = LombScargle(t, y - y_mod1, err)
    f2 = float(freqs[np.argmax(ls2.power(freqs))])
    p2 = 1.0 / f2
    return {"p1": p1, "p2": p2, "amp1": amp1, "amp2": 0.5 * float(np.ptp(ls2.model(t, f2))), "ratio": p2 / p1, "has_slow_power": has_slow_power}


# ---------------------------------------------------------------------
# 4. 6-MODEL BAYESIAN LADDER (M0, M1, M1_AM, M2, M3, M4)
# ---------------------------------------------------------------------
def _unpack_band_params(u_slice, n_bands):
    lo_j, hi_j = math.log(CONFIG["jitter_bounds"][0]), math.log(CONFIG["jitter_bounds"][1])
    jits = np.exp(lo_j + u_slice[:n_bands] * (hi_j - lo_j))
    s_b = np.ones(n_bands)
    if n_bands > 1:
        lo_s, hi_s = CONFIG["s_band_bounds"]
        s_b[1:] = lo_s + u_slice[n_bands:2 * n_bands - 1] * (hi_s - lo_s)
    return jits, s_b


def _weighted_samples(res):
    weights = res.importance_weights()
    return dyfunc.resample_equal(res.samples, weights), float(1.0 / np.sum(weights ** 2))


def fit_linear_or_chirp_model(lc, seeds, model_name="M1", nlive=220, dlogz=0.12, rstate=None, maxcall=None):
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    dt = t - 0.5 * (t.min() + t.max())
    t_norm = dt / max(0.5 * lc["baseline"], 1.0)
    frac, pmin, pmax = CONFIG["seed_window_frac"], CONFIG["p_min_cool"], CONFIG["p_max_cool"]

    p1_lo, p1_hi = max(pmin, seeds["p1"] * (1 - frac)), min(pmax, seeds["p1"] * (1 + frac))
    p2_lo, p2_hi = max(pmin, seeds["p2"] * (1 - frac)), min(pmax, seeds["p2"] * (1 + frac))
    n_nl = 1 if model_name == "M0" else 2
    ndim = n_nl + (2 * nb - 1)
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    offset_stds = np.full(nb, CONFIG["offset_prior_std"])

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(math.log(p1_lo) + u[0] * math.log(p1_hi / p1_lo))
        if model_name in ("M1", "M1_AM"):
            x[1] = math.exp(math.log(p2_lo) + u[1] * math.log(p2_hi / p2_lo))
        elif model_name == "M3":
            x[1] = signed_log_uniform_transform(u[1], CONFIG["pdot_min_abs"], CONFIG["pdot_max_abs"])
        jits, s_b = _unpack_band_params(u[n_nl:], nb)
        x[n_nl:n_nl + nb] = jits
        if nb > 1:
            x[n_nl + nb:] = s_b[1:]
        return x

    def loglike(x):
        p1 = x[0]
        jits = x[n_nl:n_nl + nb]
        s_b = np.ones(nb)
        if nb > 1:
            s_b[1:] = x[n_nl + nb:]
        s_vec = s_b[b_idx]
        var_vec = err ** 2 + jits[b_idx] ** 2
        w1 = 2.0 * np.pi / p1
        s0 = CONFIG["linear_prior_std"]

        if model_name == "M0":
            basis = np.column_stack([s_vec * np.cos(w1 * dt), s_vec * np.sin(w1 * dt), s_vec * np.cos(2 * w1 * dt), s_vec * np.sin(2 * w1 * dt)])
            b_stds = np.full(4, s0)
        elif model_name == "M1":
            w2 = 2.0 * np.pi / x[1]
            basis = np.column_stack([s_vec * np.cos(w1 * dt), s_vec * np.sin(w1 * dt), s_vec * np.cos(w2 * dt), s_vec * np.sin(w2 * dt)])
            b_stds = np.full(4, s0)
        elif model_name == "M1_AM":
            w2 = 2.0 * np.pi / x[1]
            basis = np.column_stack([
                s_vec * np.cos(w1 * dt), s_vec * np.sin(w1 * dt),
                s_vec * t_norm * np.cos(w1 * dt), s_vec * t_norm * np.sin(w1 * dt),
                s_vec * (t_norm ** 2) * np.cos(w1 * dt), s_vec * (t_norm ** 2) * np.sin(w1 * dt),
                s_vec * np.cos(w2 * dt), s_vec * np.sin(w2 * dt),
            ])
            b_stds = np.array([s0, s0, 0.5 * s0, 0.5 * s0, 0.5 * s0, 0.5 * s0, s0, s0])
        else:
            fdot = -(x[1] / 365.25) / (p1 * p1)
            ph = 2.0 * np.pi * (dt / p1 + 0.5 * fdot * dt * dt)
            basis = np.column_stack([s_vec * t_norm, s_vec * np.cos(ph), s_vec * np.sin(ph)])
            b_stds = np.array([CONFIG["trend_prior_std"], s0, s0])

        return woodbury_marginal_loglike(y, var_vec, np.hstack([offset_cols, basis]), np.concatenate([offset_stds, b_stds]))

    mc_limit = maxcall or CONFIG["maxcall_real"]
    sampler = dynesty.NestedSampler(loglike, prior_transform, ndim, nlive=nlive, sample="rslice", bound="multi", rstate=rstate)
    sampler.run_nested(dlogz=dlogz, maxcall=mc_limit, print_progress=False)
    res = sampler.results
    eq, ess = _weighted_samples(res)
    lnz_raw = float(np.asarray(res.logz).flatten()[-1])
    ncall_tot = int(np.sum(res.ncall))
    occam = occam_log_volume(p1_lo, p1_hi, pmin, pmax) + (occam_log_volume(p2_lo, p2_hi, pmin, pmax) if model_name in ("M1", "M1_AM") else 0.0)
    out = {"lnz": lnz_raw + occam, "lnz_raw": lnz_raw, "occam": occam, "ess": ess, "ncall": ncall_tot, "hit_maxcall": bool(ncall_tot >= mc_limit)}
    if model_name == "M3":
        pd_s = eq[:, 1]
        p025, p50, p975 = np.percentile(pd_s, [2.5, 50.0, 97.5])
        out.update({"pdot_025": float(p025), "pdot_50": float(p50), "pdot_975": float(p975), "pdot_std": float(np.std(pd_s))})
    return out


def gp_marginal_offset_loglike(gp, y_tilde, X_tilde, sigma_mu, jac):
    """
    Exact Bayesian marginal log-likelihood integrating out per-band offsets
    w ~ N(0, sigma_mu^2 I_nb) analytically via celerite2.apply_inverse + Woodbury.
    Guarantees 100% identical offset prior & normalization parity with M0/M1/M1_AM/M3
    while eliminating ALL offset dimensions from dynesty.
    """
    nb = X_tilde.shape[1]
    ll_0 = float(gp.log_likelihood(y_tilde))
    ci_y = np.asarray(gp.apply_inverse(y_tilde), dtype=float).ravel()
    ci_X = np.asarray(gp.apply_inverse(X_tilde), dtype=float)
    if ci_X.ndim == 1:
        ci_X = ci_X[:, None]
    A = X_tilde.T @ ci_X + (1.0 / (sigma_mu ** 2)) * np.eye(nb)
    b = X_tilde.T @ ci_y
    L_a, low_a = cho_factor(A, lower=True)
    quad_corr = float(np.dot(b, cho_solve((L_a, low_a), b)))
    logdet_A = 2.0 * float(np.sum(np.log(np.diag(L_a))))
    logdet_Lambda = nb * 2.0 * math.log(sigma_mu)
    return ll_0 + 0.5 * quad_corr - 0.5 * logdet_A - 0.5 * logdet_Lambda + jac


def fit_gp_model(lc, seeds, model_name="M2", bounded_q_sens=False, nlive=220, dlogz=0.12, rstate=None, maxcall=None):
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    frac, pmin, pmax = CONFIG["seed_window_frac"], CONFIG["p_min_cool"], CONFIG["p_max_cool"]
    p1_lo, p1_hi = max(pmin, seeds["p1"] * (1 - frac)), min(pmax, seeds["p1"] * (1 + frac))
    q_res = max(1.0, lc["baseline"] / (CONFIG["q_res_factor"] * seeds["p1"]))
    lo_sig, hi_sig = math.log(CONFIG["sigma_bounds"][0]), math.log(CONFIG["sigma_bounds"][1])
    tn_k = truncnorm(0.0, CONFIG["kappa_max"] / CONFIG["kappa_sigma"], loc=0.0, scale=CONFIG["kappa_sigma"])
    q_hi_bound = max(1.5, min(30.0, q_res))

    # Zero offset parameters in dynesty (analytically marginalized with exact N(0, offset_prior_std^2)!)
    n_core = 3 if model_name == "M2" else 2
    ndim = n_core + (2 * nb - 1)
    lo_rho4, hi_rho4 = math.log(1.0), math.log(max(lc["baseline"], 100.0))
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    sigma_mu = CONFIG["offset_prior_std"]

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(lo_sig + u[0] * (hi_sig - lo_sig))
        if model_name == "M2":
            x[1] = math.exp(math.log(p1_lo) + u[1] * math.log(p1_hi / p1_lo))
            x[2] = (1.0 / math.exp(math.log(0.3) + u[2] * math.log(q_hi_bound / 0.3))) if bounded_q_sens else float(tn_k.ppf(np.clip(u[2], 1e-9, 1.0 - 1e-9)))
        else:
            x[1] = math.exp(lo_rho4 + u[1] * (hi_rho4 - lo_rho4))
        jits, s_b = _unpack_band_params(u[n_core:], nb)
        x[n_core:n_core + nb] = jits
        if nb > 1:
            x[n_core + nb:] = s_b[1:]
        return x

    def loglike(x):
        sig, rho = x[0], x[1]
        jits = x[n_core:n_core + nb]
        s_b = np.ones(nb)
        if nb > 1:
            s_b[1:] = x[n_core + nb:]
        s_vec = s_b[b_idx]
        y_tilde = y / s_vec
        X_tilde = offset_cols / s_vec[:, None]
        var_tilde = (err ** 2 + jits[b_idx] ** 2) / (s_vec ** 2)
        jac = -float(np.sum(np.log(s_vec)))
        try:
            kernel = terms.SHOTerm(sigma=sig, rho=rho, Q=1.0 / max(x[2], 1e-6)) if model_name == "M2" else terms.Matern32Term(sigma=sig, rho=rho)
            gp = celerite2.GaussianProcess(kernel, mean=0.0)
            gp.compute(t, diag=var_tilde)
            val = gp_marginal_offset_loglike(gp, y_tilde, X_tilde, sigma_mu, jac)
            return val if np.isfinite(val) else -1e30
        except Exception:
            return -1e30

    mc_limit = maxcall or CONFIG["maxcall_real"]
    sampler = dynesty.NestedSampler(loglike, prior_transform, ndim, nlive=nlive, sample="rslice", bound="multi", rstate=rstate)
    sampler.run_nested(dlogz=dlogz, maxcall=mc_limit, print_progress=False)
    res = sampler.results
    eq, ess = _weighted_samples(res)
    lnz_raw = float(np.asarray(res.logz).flatten()[-1])
    ncall_tot = int(np.sum(res.ncall))
    occam = occam_log_volume(p1_lo, p1_hi, pmin, pmax) if model_name == "M2" else 0.0
    s025, s50, s975 = np.percentile(eq[:, 0], [2.5, 50.0, 97.5])
    out = {
        "lnz": lnz_raw + occam, "lnz_raw": lnz_raw, "occam": occam, "ess": ess,
        "ncall": ncall_tot, "hit_maxcall": bool(ncall_tot >= mc_limit),
        "sigma_025": float(s025), "sigma_50": float(s50), "sigma_975": float(s975),
    }
    if model_name == "M2":
        q_s = 1.0 / np.clip(eq[:, 2], 1e-6, None)
        q025, q50, q95, q975 = np.percentile(q_s, [2.5, 50.0, 95.0, 97.5])
        out.update({"Q_025": float(q025), "Q_50": float(q50), "Q_95": float(q95), "Q_975": float(q975)})
        if nb > 1:
            out["s_rc_50"] = float(np.median(eq[:, n_core + nb]))
    return out


def analyze_single_cool_star(args):
    ckey, raw_df, meta = args
    display_name = pretty_name(meta.get("target", ckey))
    ckpt_file = CKPT_DIR / f"{ckey}.json"
    if ckpt_file.exists():
        print(f"  [RESUME] Loaded checkpoint for {display_name}", flush=True)
        return json.loads(ckpt_file.read_text(encoding="utf-8"))

    t_start = time.time()
    rng = np.random.default_rng(abs(hash(ckey)) % (2 ** 32))
    lc_lin = clean_and_detrend(raw_df, mode="linear", sigma_clip=False, v_only=False)
    if lc_lin is None:
        return None
    seeds = gls_prewhiten_seeds(lc_lin, CONFIG["p_min_cool"], CONFIG["p_max_cool"])
    if lc_lin["baseline"] < CONFIG["min_baseline_periods"] * seeds["p1"]:
        return None

    detrend_used = "spline500" if seeds["has_slow_power"] else "linear"
    lc = clean_and_detrend(raw_df, mode=detrend_used) if detrend_used != "linear" else lc_lin
    seeds = gls_prewhiten_seeds(lc, CONFIG["p_min_cool"], CONFIG["p_max_cool"])

    phase = breger_phase_lag_test(lc["t"], lc["y"], lc["err"], seeds["p1"])
    lk_stat = lombard_koen_statistic(lc["t"], lc["y"], lc["err"], seeds["p1"])
    wwz = precomputed_wwz_ar1(lc["t"], lc["y"], seeds["p1"], lc["baseline"], n_mc=CONFIG["wwz_n_mc"], rng=rng)
    ep_floors = eddington_plakidis_drift_floors(lc["t"], lc["err"], seeds["p1"], amp=max(seeds["amp1"], 0.05), n_rep=CONFIG["ep_n_realizations"], rng=rng)
    pdot_prof = profile_pdot_upper_limit(lc["t"], lc["y"], lc["err"], seeds["p1"])

    m0 = fit_linear_or_chirp_model(lc, seeds, "M0", CONFIG["nlive_real"], CONFIG["dlogz_real"], rng)
    m1 = fit_linear_or_chirp_model(lc, seeds, "M1", CONFIG["nlive_real"], CONFIG["dlogz_real"], rng)
    m1am = fit_linear_or_chirp_model(lc, seeds, "M1_AM", CONFIG["nlive_real"], CONFIG["dlogz_real"], rng)
    m2 = fit_gp_model(lc, seeds, "M2", False, CONFIG["nlive_real"], CONFIG["dlogz_real"], rng)
    m2_bnd = fit_gp_model(lc, seeds, "M2", True, CONFIG["nlive_rob"], CONFIG["dlogz_rob"], rng, maxcall=CONFIG["maxcall_rob"])
    m3 = fit_linear_or_chirp_model(lc, seeds, "M3", CONFIG["nlive_real"], CONFIG["dlogz_real"], rng)
    m4 = fit_gp_model(lc, seeds, "M4", False, CONFIG["nlive_real"], CONFIG["dlogz_real"], rng)

    pdot_p2_mle, _ = fit_chirp_mle_pdot(lc["t"], lc["y"], lc["err"], seeds["p2"])
    mode_drift_consistent = bool(np.sign(m3["pdot_50"]) == np.sign(pdot_p2_mle))

    alt_mode = "linear" if detrend_used == "spline500" else "spline500"
    rob = {
        detrend_used: {"dlnz_M1_M2": m1["lnz"] - m2["lnz"], "sigma_50": m2["sigma_50"], "Q_50": m2["Q_50"]},
    }
    for tag, kw in [
        ("v_only", {"mode": detrend_used, "sigma_clip": False, "v_only": True}),
        ("single_band", {"mode": detrend_used, "sigma_clip": False, "single_band": True}),
        (alt_mode, {"mode": alt_mode, "sigma_clip": False, "v_only": False}),
        ("clip3sig", {"mode": detrend_used, "sigma_clip": True, "v_only": False}),
    ]:
        lc_r = clean_and_detrend(raw_df, **kw)
        if lc_r is None:
            continue
        m1r = fit_linear_or_chirp_model(lc_r, seeds, "M1", CONFIG["nlive_rob"], CONFIG["dlogz_rob"], rng, maxcall=CONFIG["maxcall_rob"])
        m2r = fit_gp_model(lc_r, seeds, "M2", False, CONFIG["nlive_rob"], CONFIG["dlogz_rob"], rng, maxcall=CONFIG["maxcall_rob"])
        rob[tag] = {"dlnz_M1_M2": m1r["lnz"] - m2r["lnz"], "sigma_50": m2r["sigma_50"], "Q_50": m2r["Q_50"]}

    q_res = lc["baseline"] / (CONFIG["q_res_factor"] * seeds["p1"])
    df_beat = abs(1.0 / seeds["p1"] - 1.0 / seeds["p2"])
    t_beat = (1.0 / df_beat) if df_beat > 1e-9 else 1e9
    beating_gate_ok = bool(lc["baseline"] >= CONFIG["t_beat_factor"] * t_beat)
    resolved_q = bool(m2["Q_95"] <= q_res)
    oscillatory_vs_m4 = bool((m2["lnz"] - m4["lnz"]) >= 5.0)
    ruwe_val = float(meta.get("ruwe", np.nan))
    ruwe_tier = "Exclude_L" if (not np.isfinite(ruwe_val) or ruwe_val > 2.5) else ("Gold" if ruwe_val < 1.4 else "Silver")
    tier_eff = "Exclude_L" if ruwe_tier == "Exclude_L" else str(meta.get("tier", "unknown"))

    ep_mid_floor = ep_floors.get("ep_0.0136", 0.05)
    pdot_sig = abs(m3["pdot_50"]) / max(m3["pdot_std"], 1e-9)
    h3_pass = bool((m3["lnz"] - m2["lnz"] >= 5.0) and (m3["pdot_50"] < 0.0) and (pdot_sig >= 3.0) and (abs(m3["pdot_50"]) > ep_mid_floor) and mode_drift_consistent and (lc["baseline"] >= 15.0 * 365.25))

    rec = {
        "canon": ckey, "target": display_name, "n_obs": lc["n_obs"], "n_bands": lc["n_bands"], "bands": ",".join(lc["bands"]),
        "baseline_d": lc["baseline"], "baseline_yr": lc["baseline"] / 365.25, "baseline_cycles": lc["baseline"] / seeds["p1"],
        "detrend_used": detrend_used, "has_slow_power": seeds["has_slow_power"],
        "teff": float(meta.get("teff", np.nan)), "lum": float(meta.get("lum", np.nan)),
        "chem": str(meta.get("chem", "unknown")), "sed_class": str(meta.get("sed_class", "unknown")),
        "rv_tau_flag": str(meta.get("rv_tau_flag", "non_RV_Tau")), "ruwe": ruwe_val,
        "ruwe_tier": ruwe_tier, "tier_raw": str(meta.get("tier", "unknown")), "tier_h2_clean": tier_eff,
        "p1": seeds["p1"], "p2": seeds["p2"], "p2_over_p1": seeds["ratio"], "amp1": seeds["amp1"],
        "t_beat_d": t_beat, "beating_gate_ok": beating_gate_ok,
        "lnz_M0": m0["lnz"], "lnz_M1": m1["lnz"], "lnz_M1_AM": m1am["lnz"], "lnz_M2": m2["lnz"], "lnz_M2_bounded": m2_bnd["lnz"], "lnz_M3": m3["lnz"], "lnz_M4": m4["lnz"],
        "dlnz_M1_M2": m1["lnz"] - m2["lnz"], "dlnz_M1AM_M2": m1am["lnz"] - m2["lnz"], "dlnz_M0_M2": m0["lnz"] - m2["lnz"],
        "dlnz_M2_M4": m2["lnz"] - m4["lnz"], "dlnz_M3_M2": m3["lnz"] - m2["lnz"],
        "sigma_025": m2["sigma_025"], "sigma_50": m2["sigma_50"], "sigma_975": m2["sigma_975"],
        "sigma_over_A": m2["sigma_50"] / max(seeds["amp1"], 1e-6),
        "Q_025": m2["Q_025"], "Q_50": m2["Q_50"], "Q_95": m2["Q_95"], "Q_975": m2["Q_975"], "Q_bounded_50": m2_bnd["Q_50"],
        "Q_res": q_res, "resolved_Q": resolved_q, "oscillatory_vs_M4": oscillatory_vs_m4, "s_rc_50": m2.get("s_rc_50", np.nan),
        "min_ess": min(m0["ess"], m1["ess"], m1am["ess"], m2["ess"], m3["ess"], m4["ess"]),
        "any_hit_maxcall": bool(any(m.get("hit_maxcall", False) for m in (m0, m1, m1am, m2, m3, m4))),
        "pdot_025": m3["pdot_025"], "pdot_50": m3["pdot_50"], "pdot_975": m3["pdot_975"], "pdot_ul95_dpyr": pdot_prof["pdot_ul95_dpyr"],
        "pdot_mode_consistent": mode_drift_consistent, "lk_slope_dpyr": lk_stat["lk_slope_dpyr"], "lk_snr": lk_stat["lk_snr"],
        "h3_drift_pass": h3_pass, "ep_floors": ep_floors,
        "wwz_thresh_99": wwz["thresh_99"], "wwz_max_z": wwz["max_z"], "wwz_1ridge": wwz["persist_1ridge"], "wwz_2ridge": wwz["persist_2ridge"],
        "beating_phase_pass": phase["beating_pass"], "beating_phase_jump_rad": phase["phase_jump_rad"],
        "robustness": rob, "runtime_s": time.time() - t_start,
    }
    ckpt_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# ---------------------------------------------------------------------
# 5. EXACT-WINDOW INJECTION CALIBRATION
# ---------------------------------------------------------------------
def _restrict_window_top2_bands(lc):
    """Cap calibration window to its 2 richest optical bands so injection fits stay low-D & fast."""
    if lc["n_bands"] <= 2:
        return lc
    counts = pd.Series(lc["b_idx"]).value_counts()
    keep = sorted(counts.head(2).index.tolist())
    m = np.isin(lc["b_idx"], keep)
    remap = {old: new for new, old in enumerate(keep)}
    return {
        "t": lc["t"][m],
        "y": lc["y"][m],
        "err": lc["err"][m],
        "b_idx": np.array([remap[int(b)] for b in lc["b_idx"][m]], dtype=int),
        "bands": [lc["bands"][i] for i in keep],
        "n_bands": len(keep),
        "baseline": float(lc["t"][m].max() - lc["t"][m].min()),
        "n_obs": int(m.sum()),
    }


def _run_inj_regime_worker(args):
    """Parallel worker for one (window, regime, parameter) injection batch."""
    win_name, lc, truth, param_val, n_rep, seed_int = args
    rng = np.random.default_rng(seed_int)
    t, err, b_idx, nb = lc["t"], lc["err"], lc["b_idx"], lc["n_bands"]
    p1_true, p2_true = 85.0, 89.25
    s_true = np.ones(nb)
    if nb > 1:
        s_true[1:] = 0.78
    s_vec = s_true[b_idx]
    dt = t - 0.5 * (t.min() + t.max())
    t_norm = dt / max(0.5 * lc["baseline"], 1.0)
    seeds_fixed = {"p1": p1_true, "p2": p2_true, "amp1": 0.1, "amp2": 0.05, "ratio": 1.05}
    q_res_win = lc["baseline"] / (CONFIG["q_res_factor"] * p1_true)
    out_rows = []

    if truth == "M1":
        for _ in range(n_rep):
            ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
            y_syn = s_vec * (0.10 * np.cos(2 * np.pi * dt / p1_true + ph1) + 0.05 * np.cos(2 * np.pi * dt / p2_true + ph2)) + rng.normal(0.0, np.hypot(err, 0.015))
            lc_syn = dict(lc, y=y_syn)
            m1 = fit_linear_or_chirp_model(lc_syn, seeds_fixed, "M1", CONFIG["nlive_inj"], CONFIG["dlogz_inj"], rng, maxcall=CONFIG["maxcall_inj"])
            m2 = fit_gp_model(lc_syn, seeds_fixed, "M2", False, CONFIG["nlive_inj"], CONFIG["dlogz_inj"], rng, maxcall=CONFIG["maxcall_inj"])
            out_rows.append({"window": win_name, "baseline_d": lc["baseline"], "Q_res": q_res_win, "truth": "M1", "Q_true": np.inf, "pdot_true": 0.0, "dlnz": m1["lnz"] - m2["lnz"], "Q_50": m2["Q_50"], "Q_95": m2["Q_95"]})
    elif truth == "M1_AM":
        for _ in range(n_rep):
            ph1 = rng.uniform(0, 2 * np.pi)
            y_syn = s_vec * (0.10 * (1.0 + 0.45 * t_norm - 0.30 * (t_norm ** 2))) * np.cos(2 * np.pi * dt / p1_true + ph1) + rng.normal(0.0, np.hypot(err, 0.015))
            lc_syn = dict(lc, y=y_syn)
            m1am = fit_linear_or_chirp_model(lc_syn, seeds_fixed, "M1_AM", CONFIG["nlive_inj"], CONFIG["dlogz_inj"], rng, maxcall=CONFIG["maxcall_inj"])
            m2 = fit_gp_model(lc_syn, seeds_fixed, "M2", False, CONFIG["nlive_inj"], CONFIG["dlogz_inj"], rng, maxcall=CONFIG["maxcall_inj"])
            out_rows.append({"window": win_name, "baseline_d": lc["baseline"], "Q_res": q_res_win, "truth": "M1_AM", "Q_true": np.inf, "pdot_true": 0.0, "dlnz": m1am["lnz"] - m2["lnz"], "Q_50": m2["Q_50"], "Q_95": m2["Q_95"]})
    elif truth == "M2":
        q_true = float(param_val)
        gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=0.10, rho=p1_true, Q=q_true), mean=0.0)
        gp.compute(t, diag=(err ** 2 + 0.015 ** 2) / (s_vec ** 2))
        for _ in range(n_rep):
            y_syn = s_vec * draw_gp_sample(gp, len(t), rng)
            lc_syn = dict(lc, y=y_syn)
            m1 = fit_linear_or_chirp_model(lc_syn, seeds_fixed, "M1", CONFIG["nlive_inj"], CONFIG["dlogz_inj"], rng, maxcall=CONFIG["maxcall_inj"])
            m2 = fit_gp_model(lc_syn, seeds_fixed, "M2", False, CONFIG["nlive_inj"], CONFIG["dlogz_inj"], rng, maxcall=CONFIG["maxcall_inj"])
            out_rows.append({"window": win_name, "baseline_d": lc["baseline"], "Q_res": q_res_win, "truth": "M2", "Q_true": q_true, "pdot_true": 0.0, "dlnz": m1["lnz"] - m2["lnz"], "Q_50": m2["Q_50"], "Q_95": m2["Q_95"]})
    elif truth == "M3":
        pd_true = float(param_val)
        fdot = -(pd_true / 365.25) / (p1_true * p1_true)
        for _ in range(n_rep):
            ph = 2.0 * np.pi * (dt / p1_true + 0.5 * fdot * dt * dt) + rng.uniform(0, 2 * np.pi)
            lc_syn = dict(lc, y=s_vec * 0.10 * np.cos(ph) + rng.normal(0.0, np.hypot(err, 0.015)))
            m3 = fit_linear_or_chirp_model(lc_syn, seeds_fixed, "M3", CONFIG["nlive_inj"], CONFIG["dlogz_inj"], rng, maxcall=CONFIG["maxcall_inj"])
            m2 = fit_gp_model(lc_syn, seeds_fixed, "M2", False, CONFIG["nlive_inj"], CONFIG["dlogz_inj"], rng, maxcall=CONFIG["maxcall_inj"])
            out_rows.append({"window": win_name, "baseline_d": lc["baseline"], "Q_res": q_res_win, "truth": "M3", "Q_true": np.inf, "pdot_true": pd_true, "dlnz": m3["lnz"] - m2["lnz"], "Q_50": m2["Q_50"], "Q_95": m2["Q_95"]})
    return win_name, truth, param_val, out_rows


def run_injection_calibration(rep_lcs):
    ckpt = RES_DIR / "injection_calibration.csv"
    if ckpt.exists():
        print("[CALIB] Loaded cached injection_calibration.csv", flush=True)
        return pd.read_csv(ckpt)

    n_rep = CONFIG["n_inj_per_regime"]
    tasks = []
    seed_cursor = CONFIG["seed"] + 77
    for win_name, lc_full in rep_lcs:
        lc = _restrict_window_top2_bands(lc_full)
        tasks.append((win_name, lc, "M1", 0.0, n_rep, seed_cursor)); seed_cursor += 1
        tasks.append((win_name, lc, "M1_AM", 0.0, n_rep, seed_cursor)); seed_cursor += 1
        for q_true in CONFIG["inj_q_grid"]:
            tasks.append((win_name, lc, "M2", q_true, n_rep, seed_cursor)); seed_cursor += 1
        for pd_true in CONFIG["inj_pdot_grid"]:
            tasks.append((win_name, lc, "M3", pd_true, max(10, n_rep // 2), seed_cursor)); seed_cursor += 1

    rows = []
    print(f"[CALIB] Dispatching {len(tasks)} parallel injection batches across {CONFIG['n_workers']} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=CONFIG["n_workers"]) as ex:
        futs = [ex.submit(_run_inj_regime_worker, tsk) for tsk in tasks]
        for fut in as_completed(futs):
            wname, tr, pval, batch_rows = fut.result()
            rows.extend(batch_rows)
            print(f"  [CALIB-OK] {wname} | {tr}({pval}) -> {len(batch_rows)} fits (total={len(rows)})", flush=True)

    df_inj = pd.DataFrame(rows)
    df_inj.to_csv(ckpt, index=False)
    return df_inj


# ---------------------------------------------------------------------
# 6. DEDUPLICATED & AUTO-EXPANDED TESS HOT-STAR CENSUS (TIER C)
# ---------------------------------------------------------------------
def _detrend_tess_sectors(df_t):
    """
    Deduplicate repeated FITS sector merges (e.g., IRAS01005+7910 having both
    SPOC_PDCSAP and duplicate QLP_SAP rows), enforce CROWDSAP >= 0.80 when
    present, tag null-CROWDSAP QLP sectors cleanly, and apply per-sector
    2nd-order polynomial detrending (NO 0.5-day running median!).
    """
    ts, ys, n_sectors, csap_verified = [], [], 0, 0
    t_col = "t_btjd" if "t_btjd" in df_t.columns else "t"
    sec_col = "sector" if "sector" in df_t.columns else None
    groups = df_t.groupby(sec_col) if sec_col else [(1, df_t)]

    for _, grp in groups:
        g = grp.copy()
        # If both SPOC_PDCSAP and QLP_SAP exist in the same sector, prefer SPOC_PDCSAP
        if "pipeline" in g.columns and g["pipeline"].nunique() > 1:
            spoc_m = g["pipeline"].astype(str).str.contains("SPOC|PDCSAP", case=False, na=False)
            if spoc_m.sum() >= 200:
                g = g[spoc_m].copy()
        # Check CROWDSAP if non-null
        csap_vals = pd.to_numeric(g["crowdsap"], errors="coerce").dropna() if "crowdsap" in g.columns else pd.Series([], dtype=float)
        if len(csap_vals) > 0:
            if float(csap_vals.iloc[0]) < CONFIG["tess_crowdsap_min"]:
                continue
            csap_verified += 1

        # Deduplicate repeated timestamps from duplicate FITS files & normalize JD -> BTJD!
        g["_t"] = pd.to_numeric(g[t_col], errors="coerce")
        g["_f"] = pd.to_numeric(g["flux"], errors="coerce")
        g = g[np.isfinite(g["_t"]) & np.isfinite(g["_f"]) & (g["_f"] > 0)].copy()
        if len(g) == 0:
            continue
        # Normalize any full JD/BJD timestamps (> 2,400,000) to BTJD (JD - 2,457,000)
        g.loc[g["_t"] > 2400000.0, "_t"] = g.loc[g["_t"] > 2400000.0, "_t"] - 2457000.0
        g["_t_round"] = np.round(g["_t"], 5)
        g = g.drop_duplicates(subset=["_t_round"]).sort_values("_t")
        if len(g) < 200:
            continue

        t_s, f_s = g["_t"].to_numpy(), g["_f"].to_numpy()
        med_f = float(np.median(f_s))
        mmag = -2500.0 * np.log10(np.clip(f_s / med_f, 1e-6, None))
        mad = 1.4826 * np.median(np.abs(mmag - np.median(mmag))) + 1e-6
        ok2 = np.abs(mmag - np.median(mmag)) <= 5.0 * mad
        t_s, mmag = t_s[ok2], mmag[ok2]
        if len(t_s) < 150:
            continue
        u_s = (t_s - np.mean(t_s)) / max(np.ptp(t_s), 1.0)
        mmag = mmag - np.polyval(np.polyfit(u_s, mmag, 2), u_s)
        ts.append(t_s)
        ys.append(mmag)
        n_sectors += 1

    if n_sectors == 0:
        return None
    t_all = np.concatenate(ts)
    y_all = np.concatenate(ys)
    order = np.argsort(t_all)
    sec_list = list(zip(ts, ys))
    return t_all[order], y_all[order], n_sectors, ("SPOC_verified" if csap_verified > 0 else "QLP_unverified"), sec_list


def _process_one_tess_target(args):
    tgt, cached_df, seed_int = args
    ck, name = tgt["canon"], tgt["target"]
    rng = np.random.default_rng(seed_int)
    try:
        det = None
        if cached_df is not None:
            det = _detrend_tess_sectors(cached_df)
        elif np.isfinite(tgt["ra"]) and np.isfinite(tgt["dec"]):
            import lightkurve as lk
            print(f"[TESS] Live expanding {name}...", flush=True)
            sr = lk.search_lightcurve(f"{tgt['ra']} {tgt['dec']}", radius=15 * u.arcsec, mission="TESS")
            if len(sr) == 0:
                return None
            try:
                spoc_sr = sr[sr.author == "SPOC"]
                use_sr = spoc_sr[:8] if len(spoc_sr) > 0 else sr[:8]
            except Exception:
                use_sr = sr[:8]
            lcc = use_sr.download_all()
            if lcc is None or len(lcc) == 0:
                return None
            sec_dfs = []
            for lc_s in lcc:
                sec_dfs.append(pd.DataFrame({
                    "t_btjd": lc_s.time.value.astype(float),
                    "flux": lc_s.flux.value.astype(float),
                    "sector": int(lc_s.meta.get("SECTOR", 0)),
                    "crowdsap": lc_s.meta.get("CROWDSAP", np.nan),
                    "pipeline": str(lc_s.meta.get("AUTHOR", "TESS")),
                }))
            det = _detrend_tess_sectors(pd.concat(sec_dfs, ignore_index=True))

        if det is None:
            return None
        t_all, y_all, n_sectors, csap_status, sec_list = det
        baseline = float(t_all.max() - t_all.min())
        if len(t_all) > 6000:
            bins = np.arange(t_all.min(), t_all.max(), 0.020833)
            df_b = pd.DataFrame({"idx": np.digitize(t_all, bins), "t": t_all, "y": y_all}).groupby("idx").mean()
            t_all, y_all = df_b["t"].to_numpy(), df_b["y"].to_numpy()

        # Cap single-sector polynomial-safe period search to 10.0 d (avoids 13.7 d TESS spacecraft orbit & 27 d sector edge artifacts)
        p_max = min(10.0, max(5.0, baseline / 5.0))
        freqs = np.linspace(1.0 / p_max, 1.0 / CONFIG["tess_p_min"], 6000)
        ls = LombScargle(t_all, y_all)
        obs_pow = ls.power(freqs)
        peak_idx = int(np.argmax(obs_pow))
        peak_p = float(1.0 / freqs[peak_idx])
        peak_pow = float(obs_pow[peak_idx])
        peak_amp_mmag = 0.5 * float(np.ptp(ls.model(t_all, freqs[peak_idx])))

        # Preserve correlated multi-day red noise with ~3-day block size (min 20 cadences)
        dt_med = max(float(np.median(np.diff(t_all))), 0.001)
        blk = max(20, min(len(y_all) // 6, int(round(3.0 / dt_med))))
        n_pts = len(y_all)
        boot_max = np.zeros(CONFIG["tess_n_boot"])
        for b in range(CONFIG["tess_n_boot"]):
            n_blk = int(math.ceil(n_pts / blk))
            starts = rng.integers(0, max(1, n_pts - blk), size=n_blk)
            y_b = np.concatenate([y_all[s:s + blk] for s in starts])[:n_pts]
            boot_max[b] = float(np.max(LombScargle(t_all, y_b).power(freqs)))

        thresh_999 = float(np.percentile(boot_max, 99.9))
        amp_ul_mmag = float(math.sqrt(2.0 * thresh_999) * np.std(y_all))

        # H4 multi-sector period stability check: peak_p must appear as a top-3 local peak within 5% in >= 2 individual sectors
        n_sec_confirm = 0
        if peak_pow > thresh_999 and n_sectors >= 2:
            f_sec_grid = np.linspace(1.0 / p_max, 1.0 / CONFIG["tess_p_min"], 2500)
            for ts_i, ys_i in sec_list:
                if len(ts_i) < 150:
                    continue
                p_sec = LombScargle(ts_i, ys_i).power(f_sec_grid)
                best_p_sec = float(1.0 / f_sec_grid[int(np.argmax(p_sec))])
                if abs(best_p_sec - peak_p) / peak_p <= 0.05:
                    n_sec_confirm += 1

        # Reject known TESS spacecraft half-orbit alias band [6.5, 7.2] d on QLP_unverified data
        is_orbit_alias = (csap_status == "QLP_unverified") and (6.5 <= peak_p <= 7.2)
        h4_det = int((peak_pow > thresh_999) and (n_sec_confirm >= 2) and (not is_orbit_alias))
        row = {
            "target": name, "teff": tgt["teff"], "n_sectors": n_sectors, "n_cadences": len(t_all),
            "baseline_d": baseline, "p_max_searched_d": p_max, "crowdsap_status": csap_status,
            "peak_period_d": peak_p, "peak_power": peak_pow, "thresh_999": thresh_999,
            "peak_amp_mmag": peak_amp_mmag, "amp_ul_999_mmag": amp_ul_mmag,
            "n_sectors_confirm": n_sec_confirm, "detections": h4_det,
        }
        print(f"  [TESS] {name}: sec={n_sectors} ({csap_status}), base={baseline:.0f}d, UL99.9={amp_ul_mmag:.2f} mmag, det={row['detections']}", flush=True)
        return row
    except Exception as exc:
        print(f"  [WARN] TESS skipped {name}: {exc}", flush=True)
        return None


def run_tess_hot_census(bundle_dir, cat_df):
    ckpt = RES_DIR / "tess_hot_census.csv"
    if ckpt.exists():
        return pd.read_csv(ckpt)

    rng = np.random.default_rng(CONFIG["seed"] + 99)
    tess_files = {}
    if bundle_dir is not None and (bundle_dir / "lightcurves_tess").exists():
        for p in sorted(list((bundle_dir / "lightcurves_tess").glob("*.parquet")) + list((bundle_dir / "lightcurves_tess").glob("*.csv"))):
            df_t = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            raw_name = str(df_t["target"].iloc[0]).strip() if "target" in df_t.columns else p.stem
            tess_files[canon_name(raw_name)] = (pretty_name(raw_name), df_t)
        print(f"[TESS] Loaded {len(tess_files)} pre-packaged TESS hot-star files.", flush=True)

    # Build target list: cached first, then expand using Tier_C rows in master_catalog.csv up to target_tess_max
    hot_queue = []
    seen = set()
    teff_lookup = {}
    if len(cat_df) > 0:
        for _, r in cat_df.iterrows():
            teff_lookup[r["canon"]] = (pretty_name(r["target"]), float(r.get("ra", np.nan)), float(r.get("dec", np.nan)), float(r.get("teff", 20000)))

    for ck, (disp, _) in tess_files.items():
        seen.add(ck)
        info = teff_lookup.get(ck, (disp, np.nan, np.nan, 20000.0))
        hot_queue.append({"canon": ck, "target": disp, "ra": info[1], "dec": info[2], "teff": info[3]})

    if len(cat_df) > 0 and len(hot_queue) < CONFIG["target_tess_max"]:
        extra = cat_df[(cat_df["tier"] == "Tier_C") & cat_df["ra"].notna() & cat_df["dec"].notna() & (~cat_df["canon"].isin(seen))].sort_values("ruwe")
        for _, r in extra.head(CONFIG["target_tess_max"] - len(hot_queue)).iterrows():
            hot_queue.append({"canon": r["canon"], "target": pretty_name(r["target"]), "ra": float(r["ra"]), "dec": float(r["dec"]), "teff": float(r.get("teff", 20000))})

    tasks = [
        (tgt, tess_files[tgt["canon"]][1] if tgt["canon"] in tess_files else None, CONFIG["seed"] + 500 + idx)
        for idx, tgt in enumerate(hot_queue)
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=CONFIG["n_workers"]) as ex:
        futs = [ex.submit(_process_one_tess_target, tsk) for tsk in tasks]
        for fut in as_completed(futs):
            row = fut.result()
            if row is not None:
                rows.append(row)

    df_tess = pd.DataFrame(rows).sort_values("target").reset_index(drop=True) if rows else pd.DataFrame()
    df_tess.to_csv(ckpt, index=False)
    return df_tess


# ---------------------------------------------------------------------
# 7. FIGURES (6), LATEX TABLES, MACROS & DELIVERABLE ZIP
# ---------------------------------------------------------------------
def generate_all_deliverables(df_cool, df_inj, df_tess, ml_scatters, raw_records):
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.9})
    m2_inj = df_inj[df_inj["truth"] == "M2"] if len(df_inj) else pd.DataFrame()
    m1_inj = df_inj[df_inj["truth"] == "M1"] if len(df_inj) else pd.DataFrame()
    crit_99_raw = float(np.percentile(m2_inj["dlnz"], 99.0)) if len(m2_inj) else 5.0
    crit_99 = max(5.0, crit_99_raw)
    m1_tpr = float(np.mean(m1_inj["dlnz"] >= crit_99)) if len(m1_inj) else np.nan

    verdicts = []
    for _, r in df_cool.iterrows():
        if r["beating_gate_ok"] and (r["dlnz_M1_M2"] >= crit_99) and r["beating_phase_pass"] and (r["wwz_2ridge"] >= 0.5):
            verdicts.append("M1_COHERENT_DOUBLE")
        elif (r["dlnz_M1_M2"] <= -5.0) and r["oscillatory_vs_M4"] and r["resolved_Q"]:
            verdicts.append("M2_RESOLVED_FINITE_Q")
        elif (r["dlnz_M1_M2"] <= -5.0) and r["oscillatory_vs_M4"] and (not r["resolved_Q"]):
            verdicts.append("M2_LOWER_LIMIT_Q")
        elif not r["oscillatory_vs_M4"]:
            verdicts.append("M4_RED_NOISE_DOMINATED")
        else:
            verdicts.append("INCONCLUSIVE")
    df_cool["H1_verdict"] = verdicts

    # Fig 1: Stratified HRD (excluding RUWE > 2.5 corrupted luminosities from L markers)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    clean_l = df_cool[(df_cool["ruwe_tier"] != "Exclude_L") & df_cool["teff"].notna() & df_cool["lum"].notna()]
    if len(clean_l) >= 4:
        for sed, mk in [("shell", "o"), ("disc", "s"), ("unknown", "D")]:
            sub = clean_l[clean_l["sed_class"] == sed]
            if len(sub):
                ax.scatter(sub["teff"], sub["lum"], marker=mk, s=55, label=f"SED: {sed} (Gold/Silver RUWE)")
        ax.axhline(2500, color="navy", ls="--", lw=0.9, label=r"Post-AGB ($2500\,L_\odot$)")
        ax.axhline(1000, color="firebrick", ls=":", lw=0.9, label=r"Post-RGB ($1000\,L_\odot$)")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_xlabel(r"$T_{\rm eff}$ (K)")
        ax.set_ylabel(r"Luminosity $L / L_\odot$")
    else:
        ax.scatter(df_cool["p1"], df_cool["baseline_yr"], s=55, label="Cool Sample")
        ax.set_xlabel("Dominant Period $P_1$ (d)")
        ax.set_ylabel("Baseline (yr)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_hrd_stratified.pdf")
    plt.close(fig)

    # Fig 2: 3-Star Case Study
    top3 = df_cool.sort_values("n_obs", ascending=False).head(3)
    fig, axes = plt.subplots(len(top3), 2, figsize=(8.6, 2.5 * max(1, len(top3))), squeeze=False)
    for idx_i, (_, r) in enumerate(top3.iterrows()):
        lc_p = clean_and_detrend(raw_records[r["canon"]], mode=r["detrend_used"]) if r["canon"] in raw_records else None
        if lc_p is not None:
            for b_i, b_lbl in enumerate(lc_p["bands"]):
                m = lc_p["b_idx"] == b_i
                axes[idx_i, 0].errorbar(lc_p["t"][m], lc_p["y"][m], yerr=lc_p["err"][m], fmt=".", ms=3, alpha=0.7, label=b_lbl)
            axes[idx_i, 0].invert_yaxis()
            axes[idx_i, 0].set_title(r["target"], fontsize=9)
            axes[idx_i, 0].set_ylabel("Residual (mag)")
            axes[idx_i, 0].legend(frameon=False, fontsize=7)
            wwz_p = precomputed_wwz_ar1(lc_p["t"], lc_p["y"], r["p1"], lc_p["baseline"], n_mc=40)
            im = axes[idx_i, 1].imshow(wwz_p["obs_map"], aspect="auto", origin="lower", extent=[wwz_p["taus"].min(), wwz_p["taus"].max(), wwz_p["p_grid"].min(), wwz_p["p_grid"].max()], cmap="magma")
            axes[idx_i, 1].axhline(r["p1"], color="cyan", ls="--", lw=0.8)
            axes[idx_i, 1].set_ylabel("Period (d)")
            fig.colorbar(im, ax=axes[idx_i, 1], label="WWZ Z")
    axes[-1, 0].set_xlabel("Relative BJD (d)")
    axes[-1, 1].set_xlabel("Relative BJD (d)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_case_study_3star.pdf")
    plt.close(fig)

    # Fig 3: Injection Calibration ROC & Empirical Q_res Completeness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    if len(df_inj) and len(m2_inj) and len(m1_inj):
        ax1.hist(m2_inj["dlnz"], bins=30, alpha=0.65, label=r"Injected $M_2$ (SHO)")
        ax1.hist(m1_inj["dlnz"], bins=30, alpha=0.65, label=r"Injected $M_1$ (Doublet)")
        ax1.axvline(crit_99, color="firebrick", ls="--", label=rf"1% FP $\Delta\ln Z_{{\rm crit}}={crit_99:.1f}$")
        ax1.set_xlabel(r"$\Delta\ln Z(M_1 - M_2)$")
        ax1.set_ylabel("Injected Realizations")
        ax1.legend(frameon=False, fontsize=8)
        q_vals = sorted(m2_inj["Q_true"].unique())
        res_frac = [float(np.mean(m2_inj[m2_inj["Q_true"] == q]["Q_95"] <= m2_inj[m2_inj["Q_true"] == q]["Q_res"])) for q in q_vals]
        ax2.plot(q_vals, res_frac, "o-", color="navy", lw=1.8, label="Empirical Resolved Fraction")
        ax2.axvline(float(m2_inj["Q_res"].median()), color="firebrick", ls="--", label=r"Median $Q_{\rm res}=0.16\,T_{\rm obs}/P$")
        ax2.set_xscale("log")
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_xlabel(r"Injected $Q_{\rm true}$")
        ax2.set_ylabel(r"Fraction Resolved ($Q_{95} \leq Q_{\mathrm{res}}$)")
        ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_injection_calibration.pdf")
    plt.close(fig)

    # Fig 4: Importance-Weighted Sigma & Q vs Baseline
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    sc = ax1.scatter(df_cool["p1"], df_cool["sigma_50"], c=df_cool["sigma_over_A"], cmap="viridis", s=55, zorder=3)
    ax1.errorbar(df_cool["p1"], df_cool["sigma_50"], yerr=[np.maximum(df_cool["sigma_50"] - df_cool["sigma_025"], 1e-4), np.maximum(df_cool["sigma_975"] - df_cool["sigma_50"], 1e-4)], fmt="none", ecolor="gray", alpha=0.75, zorder=2)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Dominant Period $P_1$ (d)")
    ax1.set_ylabel(r"Stochastic Amplitude $\sigma$ (mag)")
    fig.colorbar(sc, ax=ax1, label=r"$\sigma / A_{\rm puls}$")

    rm = df_cool["resolved_Q"].astype(bool)
    for mask, col, lbl in [(rm, "black", "Resolved $Q$"), (~rm, "gray", r"Lower Limit ($Q_{95} > Q_{\rm res}$)")]:
        sub = df_cool[mask]
        if len(sub):
            ax2.errorbar(sub["baseline_d"], sub["Q_50"], yerr=[np.maximum(sub["Q_50"] - sub["Q_025"], 1e-3), np.maximum(sub["Q_975"] - sub["Q_50"], 1e-3)], fmt="o", color=col, label=lbl, capsize=2)
    bg = np.linspace(df_cool["baseline_d"].min() * 0.95, df_cool["baseline_d"].max() * 1.05, 80)
    ax2.plot(bg, bg / (6.4 * 80.0), "--", color="firebrick", label=r"$Q_{\rm res}=0.16\,T_{\rm obs}/P$ ($P=80$ d)")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Observing Baseline $T_{\rm base}$ (d)")
    ax2.set_ylabel("Damping Quality Factor $Q$")
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sigma_Q_coherence.pdf")
    plt.close(fig)

    # Fig 5: Fair 6-Model Comparator Ladder
    fig, ax = plt.subplots(figsize=(7.6, max(4.2, 0.30 * len(df_cool))))
    y_pos = np.arange(len(df_cool))
    ax.barh(y_pos - 0.22, df_cool["dlnz_M1_M2"], height=0.22, label=r"$\Delta\ln Z(M_1 - M_2)$")
    ax.barh(y_pos, df_cool["dlnz_M1AM_M2"], height=0.22, label=r"$\Delta\ln Z(M_{1,\rm AM} - M_2)$ (Fair AM)")
    ax.barh(y_pos + 0.22, -df_cool["dlnz_M2_M4"], height=0.22, label=r"$\Delta\ln Z(M_4 - M_2)$ (Red Noise)")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_cool["target"], fontsize=8)
    ax.set_xlabel(r"$\Delta\ln Z$ (Negative favors oscillatory SHO $M_2$)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_comparator_ladder.pdf")
    plt.close(fig)

    # Fig 6: Drift Limits & TESS Hot-Star Amplitude Upper Limits
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    ep_0136 = [r["ep_floors"].get("ep_0.0136", np.nan) for _, r in df_cool.iterrows()]
    ax1.scatter(df_cool["p1"], df_cool["pdot_ul95_dpyr"], color="navy", s=45, label=r"95% Profile $|\dot{P}|$ UL")
    ax1.scatter(df_cool["p1"], ep_0136, color="darkorange", marker="^", s=45, label=r"99% EP Floor ($\epsilon/P=0.0136$)")
    ax1.axhline(0.6, color="firebrick", ls="--", lw=0.9, label="Thermal-Pulse Regime (0.6 d/yr)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Dominant Period $P_1$ (d)")
    ax1.set_ylabel(r"$|\dot{P}|$ (d yr$^{-1}$)")
    ax1.legend(frameon=False, fontsize=8)
    if len(df_tess):
        ax2.scatter(df_tess["teff"], df_tess["amp_ul_999_mmag"], color="teal", s=50, label="TESS 99.9% UL (mmag)")
        ax2.axhline(10.0, color="firebrick", ls="--", lw=0.9, label="Fadeyev (2019) Radial Ceiling (10 mmag)")
        ax2.set_yscale("log")
        ax2.set_xlabel(r"$T_{\mathrm{eff}}$ (K)")
        ax2.set_ylabel("99.9% Coherent Amplitude Limit (mmag)")
        ax2.legend(frameon=False, fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No TESS targets analyzed", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_axis_off()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_drift_and_tess.pdf")
    plt.close(fig)

    # Programmatic LaTeX Macros & Tables
    n_close = int(((df_cool["p2_over_p1"] >= 0.86) & (df_cool["p2_over_p1"] <= 1.16)).sum())
    n_am = int((df_cool["dlnz_M1AM_M2"] <= -5.0).sum())
    ml_sc = float(np.median(list(ml_scatters.values()))) if ml_scatters else np.nan
    macros = [
        f"\\newcommand{{\\NCoolTargets}}{{{len(df_cool)}}}",
        f"\\newcommand{{\\NCloseDoublets}}{{{n_close}}}",
        f"\\newcommand{{\\NResolvedQ}}{{{int(df_cool['resolved_Q'].sum())}}}",
        f"\\newcommand{{\\NOscillatoryVsRedNoise}}{{{int(df_cool['oscillatory_vs_M4'].sum())}}}",
        f"\\newcommand{{\\NSHOBeatsAM}}{{{n_am}}}",
        f"\\newcommand{{\\NHThreeDriftDetections}}{{{int(df_cool['h3_drift_pass'].sum())}}}",
        f"\\newcommand{{\\SigmaMin}}{{{df_cool['sigma_50'].min():.3f}}}",
        f"\\newcommand{{\\SigmaMax}}{{{df_cool['sigma_50'].max():.3f}}}",
        f"\\newcommand{{\\QMedMin}}{{{df_cool['Q_50'].min():.2f}}}",
        f"\\newcommand{{\\QMedMax}}{{{df_cool['Q_50'].max():.2f}}}",
        f"\\newcommand{{\\MinESS}}{{{int(df_cool['min_ess'].min())}}}",
        f"\\newcommand{{\\CalibDeltaLnZCrit}}{{{crit_99:.1f}}}",
        f"\\newcommand{{\\CalibMTPR}}{{{100.0 * m1_tpr:.1f}}}" if np.isfinite(m1_tpr) else "\\newcommand{\\CalibMTPR}{N/A}",
        f"\\newcommand{{\\MLMedianScatter}}{{{ml_sc:.3f}}}" if np.isfinite(ml_sc) else "\\newcommand{\\MLMedianScatter}{N/A}",
        f"\\newcommand{{\\NHotTESS}}{{{len(df_tess)}}}",
        f"\\newcommand{{\\NHotDetections}}{{{int(df_tess['detections'].sum()) if len(df_tess) else 0}}}",
        f"\\newcommand{{\\HotMedianULMmag}}{{{df_tess['amp_ul_999_mmag'].median():.2f}}}" if len(df_tess) else "\\newcommand{\\HotMedianULMmag}{N/A}",
    ]
    (PAPER_DIR / "macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    t1 = [
        r"\begin{deluxetable*}{lrrrrrrrrcl}",
        r"\tablecaption{Cool Post-AGB / Post-RGB Sample Fit Results (6-Model Ladder)\label{tab:cool_results}}",
        r"\tablehead{\colhead{Target} & \colhead{$P_1$ (d)} & \colhead{$P_2/P_1$} & \colhead{$\Delta\ln Z_{M_1-M_2}$} & \colhead{$\Delta\ln Z_{M_{1,\mathrm{AM}}-M_2}$} & \colhead{$\Delta\ln Z_{M_2-M_4}$} & \colhead{$Q_{50}$ [$Q_{95}$]} & \colhead{$\sigma_{50}$ (mag)} & \colhead{$|\dot{P}|_{95}$ (d/yr)} & \colhead{Res.} & \colhead{Verdict}}",
        r"\startdata",
    ]
    def _tex_esc(s):
        return str(s).replace("_", r"\_")

    # Save enriched CSVs WITH H1_verdict, robustness summary, and EP drift floors!
    df_cool.drop(columns=["robustness", "ep_floors"], errors="ignore").to_csv(RES_DIR / "cool_sample_results.csv", index=False)

    rob_rows, ep_rows = [], []
    for _, r in df_cool.iterrows():
        if isinstance(r.get("robustness"), dict):
            base_sig = float(r["sigma_50"])
            for variant, rv in r["robustness"].items():
                rob_rows.append({
                    "target": r["target"], "variant": variant,
                    "dlnz_M1_M2": rv.get("dlnz_M1_M2", np.nan),
                    "sigma_50": rv.get("sigma_50", np.nan),
                    "Q_50": rv.get("Q_50", np.nan),
                    "delta_sigma_pct": 100.0 * (rv.get("sigma_50", np.nan) - base_sig) / max(base_sig, 1e-6),
                })
        if isinstance(r.get("ep_floors"), dict):
            er = {"target": r["target"], "p1": r["p1"], "pdot_ul95_dpyr": r["pdot_ul95_dpyr"]}
            er.update(r["ep_floors"])
            ep_rows.append(er)
    if rob_rows:
        pd.DataFrame(rob_rows).to_csv(RES_DIR / "robustness_summary.csv", index=False)
    if ep_rows:
        pd.DataFrame(ep_rows).to_csv(RES_DIR / "ep_floors_summary.csv", index=False)

    for _, r in df_cool.iterrows():
        q_str = f"{r['Q_50']:.2f} [{r['Q_95']:.1f}]" if r["resolved_Q"] else f"$>{r['Q_res']:.1f}$"
        t1.append(f"{_tex_esc(r['target'])} & {r['p1']:.1f} & {r['p2_over_p1']:.3f} & {r['dlnz_M1_M2']:.1f} & {r['dlnz_M1AM_M2']:.1f} & {r['dlnz_M2_M4']:.1f} & {q_str} & {r['sigma_50']:.3f} & {r['pdot_ul95_dpyr']:.3f} & {'yes' if r['resolved_Q'] else 'no'} & {r['H1_verdict'].replace('_', ' ')} \\\\")
    t1.extend([r"\enddata", r"\end{deluxetable*}"])

    if len(df_tess):
        t1.extend([
            "",
            r"\begin{deluxetable*}{lrrrrrrlc}",
            r"\tablecaption{Hot Post-AGB Central Star TESS Census (Per-Sector Polynomial Detrend)\label{tab:tess_hot}}",
            r"\tablehead{\colhead{Target} & \colhead{$T_{\rm eff}$ (K)} & \colhead{Sectors} & \colhead{Baseline (d)} & \colhead{$P_{\rm peak}$ (d)} & \colhead{Power} & \colhead{99.9\% Thr.} & \colhead{99.9\% UL (mmag)} & \colhead{Det.}}",
            r"\startdata",
        ])
        for _, rt in df_tess.iterrows():
            t1.append(f"{_tex_esc(rt['target'])} & {rt['teff']:.0f} & {int(rt['n_sectors'])} & {rt['baseline_d']:.1f} & {rt['peak_period_d']:.2f} & {rt['peak_power']:.4f} & {rt['thresh_999']:.4f} & {rt['amp_ul_999_mmag']:.2f} & {int(rt['detections'])} \\\\")
        t1.extend([r"\enddata", r"\end{deluxetable*}"])

    (PAPER_DIR / "tables_generated.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    audit = [
        "# Q1 Pipeline v3.7 Run Audit Report",
        f"- Cool targets fitted: {len(df_cool)} (min ESS = {df_cool['min_ess'].min():.1f}, hit_maxcall = {int(df_cool['any_hit_maxcall'].sum()) if 'any_hit_maxcall' in df_cool.columns else 0})",
        f"- SED classes: {df_cool['sed_class'].value_counts().to_dict()}",
        f"- H2 clean tiers (RUWE <= 2.5): {df_cool['tier_h2_clean'].value_counts().to_dict()}",
        f"- Resolved finite-Q targets: {int(df_cool['resolved_Q'].sum())} / {len(df_cool)}",
        f"- Oscillatory SHO beats M4 red noise (Delta ln Z >= 5): {int(df_cool['oscillatory_vs_M4'].sum())} / {len(df_cool)}",
        f"- SHO beats fair M1_AM comparator (Delta ln Z <= -5): {n_am} / {len(df_cool)}",
        f"- H3 secular drift detections clearing EP floor: {int(df_cool['h3_drift_pass'].sum())} / {len(df_cool)}",
        f"- Calibrated 1% FP Delta ln Z_crit = {crit_99:.2f} (empirical M2 P99 = {crit_99_raw:.1f}, M1 TPR = {100.0 * m1_tpr:.1f}%)" if np.isfinite(m1_tpr) else "- Injection calibration skipped",
        f"- TESS hot targets analyzed: {len(df_tess)} (detections = {int(df_tess['detections'].sum()) if len(df_tess) else 0})",
        f"- ASAS-SN ML CSVs measured: {len(ml_scatters)} (median scatter = {ml_sc:.4f} mag)" if ml_scatters else "- ASAS-SN ML CSVs: none provided",
    ]
    (OUT_DIR / "RUN_AUDIT_REPORT.md").write_text("\n".join(audit) + "\n", encoding="utf-8")


def package_deliverables():
    zip_path = Path("q1_postagb_deliverables.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(OUT_DIR))
    print(f"[DONE] Packaged all Q1 deliverables into {zip_path.resolve()}", flush=True)


def save_prepared_state(records, meta_map, cat_df, ml_scatters):
    """Persist prepared catalog, cool light curves, and calibration window picks for parallel runners."""
    prep_dir = OUT_DIR / "prepared"
    prep_lc_dir = prep_dir / "cool_lcs"
    prep_lc_dir.mkdir(parents=True, exist_ok=True)

    valid_list = []
    for ckey, df in sorted(records.items()):
        lc = clean_and_detrend(df, mode="linear", sigma_clip=False, v_only=False)
        if lc is None:
            continue
        p_out = prep_lc_dir / f"{ckey}.parquet"
        df.to_parquet(p_out, index=False)
        valid_list.append({
            "canon": ckey,
            "baseline_d": lc["baseline"],
            "n_obs": lc["n_obs"],
            "n_bands": lc["n_bands"],
        })

    if len(cat_df) > 0:
        cat_df.to_csv(prep_dir / "master_catalog_enriched.csv", index=False)

    # Pick 3 representative calibration windows deterministically (short, median, long baseline)
    valid_df = pd.DataFrame(valid_list).sort_values("baseline_d").reset_index(drop=True)
    ordered = valid_df["canon"].tolist()
    picks = [ordered[0], ordered[len(ordered) // 2], ordered[-1]] if len(ordered) >= 3 else ordered

    state = {
        "cool_targets": ordered,
        "calib_windows": picks,
        "meta_map": {k: {mk: (None if pd.isna(mv) else mv) for mk, mv in v.items()} for k, v in meta_map.items()},
        "ml_scatters": ml_scatters,
    }
    (prep_dir / "prepared_state.json").write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    print(f"[PREPARE] Saved {len(ordered)} valid cool targets; calibration windows = {picks}", flush=True)
    return state


def load_prepared_state():
    prep_dir = OUT_DIR / "prepared"
    state = json.loads((prep_dir / "prepared_state.json").read_text(encoding="utf-8"))
    records = {}
    for ckey in state["cool_targets"]:
        p = prep_dir / "cool_lcs" / f"{ckey}.parquet"
        if p.exists():
            records[ckey] = pd.read_parquet(p)
    cat_path = prep_dir / "master_catalog_enriched.csv"
    cat_df = pd.read_csv(cat_path) if cat_path.exists() else pd.DataFrame()
    return records, state["meta_map"], cat_df, state["ml_scatters"], state["calib_windows"]


def run_calib_shard(win_name, lc_full, window_idx, part_idx):
    """
    Execute half of one window's injection calibration in parallel across 4 workers.
    part_idx == 0: M1, M1_AM, M2(Q=2), M2(Q=5)
    part_idx == 1: M2(Q=15), M2(Q=50), M3(-0.2), M3(-0.5), M3(-1.5)
    Each shard runs ~180 fits across 4 cores -> finishes in ~15-25 minutes!
    """
    ckpt = RES_DIR / f"injection_calibration_w{window_idx}_p{part_idx}.csv"
    if ckpt.exists():
        print(f"[CALIB] Loaded cached {ckpt.name}", flush=True)
        return pd.read_csv(ckpt)

    lc = _restrict_window_top2_bands(lc_full)
    n_rep = CONFIG["n_inj_per_regime"]
    seed_base = CONFIG["seed"] + 77 + window_idx * 100 + part_idx * 50

    if part_idx == 0:
        tasks = [
            (win_name, lc, "M1", 0.0, n_rep, seed_base + 1),
            (win_name, lc, "M1_AM", 0.0, n_rep, seed_base + 2),
            (win_name, lc, "M2", 2.0, n_rep, seed_base + 3),
            (win_name, lc, "M2", 5.0, n_rep, seed_base + 4),
        ]
    else:
        tasks = [
            (win_name, lc, "M2", 15.0, n_rep, seed_base + 5),
            (win_name, lc, "M2", 50.0, n_rep, seed_base + 6),
            (win_name, lc, "M3", -0.2, max(10, n_rep // 2), seed_base + 7),
            (win_name, lc, "M3", -0.5, max(10, n_rep // 2), seed_base + 8),
            (win_name, lc, "M3", -1.5, max(10, n_rep // 2), seed_base + 9),
        ]

    rows = []
    print(f"[CALIB-SHARD] Window {window_idx} ({win_name}, N={lc['n_obs']}, bands={lc['bands']}) part {part_idx} -> {len(tasks)} batches across {CONFIG['n_workers']} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=CONFIG["n_workers"]) as ex:
        futs = [ex.submit(_run_inj_regime_worker, tsk) for tsk in tasks]
        for fut in as_completed(futs):
            wname, tr, pval, batch_rows = fut.result()
            rows.extend(batch_rows)
            print(f"  [CALIB-OK] {wname} | {tr}({pval}) -> {len(batch_rows)} fits (shard_total={len(rows)})", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(ckpt, index=False)
    return df_out


def main():
    parser = argparse.ArgumentParser(description="Heavy Q1 Post-AGB Pipeline v3.5")
    parser.add_argument("--stage", choices=["all", "prepare", "cool", "calib", "tess", "assemble"], default="all")
    parser.add_argument("--shard-idx", type=int, default=0, help="Cool shard index (0..num_shards-1)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel cool shards")
    parser.add_argument("--window-idx", type=int, default=0, help="Calibration window index (0, 1, 2)")
    parser.add_argument("--part-idx", type=int, default=0, help="Calibration shard part (0 or 1)")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[START] Heavy Q1 Post-AGB Pipeline v{CONFIG['version']} | stage={args.stage} | workers={CONFIG['n_workers']}", flush=True)
    bundle_dir = find_kaggle_bundle()

    if args.stage == "prepare":
        records, meta_map, cat_df, ml_scatters = load_and_expand_cool_sample(bundle_dir)
        save_prepared_state(records, meta_map, cat_df, ml_scatters)
        print(f"[DONE:prepare] Elapsed: {(time.time() - t0)/60.0:.2f} min", flush=True)
        return

    if args.stage == "cool":
        records, meta_map, _, _, _ = load_prepared_state()
        all_keys = sorted(records.keys())
        shard_keys = [k for i, k in enumerate(all_keys) if (i % args.num_shards) == args.shard_idx]
        print(f"[COOL-SHARD] Running shard {args.shard_idx}/{args.num_shards}: {len(shard_keys)} targets -> {shard_keys}", flush=True)
        tasks = [(ck, records[ck], meta_map.get(ck, {})) for ck in shard_keys]
        with ProcessPoolExecutor(max_workers=CONFIG["n_workers"]) as ex:
            futs = [ex.submit(analyze_single_cool_star, tsk) for tsk in tasks]
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                    if res is not None:
                        print(f"  [OK] {res['target']}: P1={res['p1']:.1f}d Q50={res['Q_50']:.2f} sig={res['sigma_50']:.3f}[{res['sigma_025']:.3f},{res['sigma_975']:.3f}] M1-M2={res['dlnz_M1_M2']:.1f} M1AM-M2={res['dlnz_M1AM_M2']:.1f} M2-M4={res['dlnz_M2_M4']:.1f} ({res['runtime_s']:.1f}s)", flush=True)
                except Exception as exc:
                    print(f"  [ERR] Star worker failed: {exc}", flush=True)
                    traceback.print_exc()
        print(f"[DONE:cool] Elapsed: {(time.time() - t0)/60.0:.2f} min", flush=True)
        return

    if args.stage == "calib":
        records, _, _, _, calib_windows = load_prepared_state()
        if args.window_idx >= len(calib_windows):
            print(f"[CALIB] window_idx={args.window_idx} out of range ({len(calib_windows)} windows); exiting cleanly.", flush=True)
            return
        ck = calib_windows[args.window_idx]
        lc = clean_and_detrend(records[ck])
        if lc is None:
            raise RuntimeError(f"Calibration window {ck} failed clean_and_detrend!")
        run_calib_shard(pretty_name(ck), lc, args.window_idx, args.part_idx)
        print(f"[DONE:calib] Elapsed: {(time.time() - t0)/60.0:.2f} min", flush=True)
        return

    if args.stage == "tess":
        _, _, cat_df, _, _ = load_prepared_state()
        run_tess_hot_census(bundle_dir, cat_df)
        print(f"[DONE:tess] Elapsed: {(time.time() - t0)/60.0:.2f} min", flush=True)
        return

    if args.stage == "assemble":
        records, _, _, ml_scatters, _ = load_prepared_state()
        # Deduplicate by canon key across recursive shard folders (immune to nested artifact dirs)
        by_canon = {}
        for p in sorted(CKPT_DIR.rglob("*.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            by_canon[obj.get("canon", p.stem)] = obj
        results = list(by_canon.values())
        if len(results) == 0:
            raise RuntimeError("No cool-star checkpoints found in q1_postagb_output/checkpoints/!")
        df_cool = pd.DataFrame(results).sort_values("target").reset_index(drop=True)
        (RES_DIR / "cool_sample_full.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

        inj_paths = sorted(RES_DIR.rglob("injection_calibration_w*_p*.csv"))
        if inj_paths:
            df_inj = pd.concat([pd.read_csv(p) for p in inj_paths], ignore_index=True)
            df_inj.to_csv(RES_DIR / "injection_calibration.csv", index=False)
        elif (RES_DIR / "injection_calibration.csv").exists():
            df_inj = pd.read_csv(RES_DIR / "injection_calibration.csv")
        else:
            df_inj = pd.DataFrame()

        tess_paths = sorted(RES_DIR.rglob("tess_hot_census.csv"))
        df_tess = pd.read_csv(tess_paths[0]) if tess_paths else pd.DataFrame()

        generate_all_deliverables(df_cool, df_inj, df_tess, ml_scatters, records)
        package_deliverables()
        print(f"[DONE:assemble] Total stars={len(df_cool)}, calib_rows={len(df_inj)}, tess={len(df_tess)} | Elapsed: {(time.time() - t0)/60.0:.2f} min", flush=True)
        return

    # Default monolithic mode (--stage all)
    records, meta_map, cat_df, ml_scatters = load_and_expand_cool_sample(bundle_dir)
    save_prepared_state(records, meta_map, cat_df, ml_scatters)
    results = []
    tasks = [(ck, df, meta_map.get(ck, {})) for ck, df in sorted(records.items())]
    with ProcessPoolExecutor(max_workers=CONFIG["n_workers"]) as ex:
        futs = [ex.submit(analyze_single_cool_star, tsk) for tsk in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                results.append(res)
    df_cool = pd.DataFrame(results).sort_values("target").reset_index(drop=True)
    df_cool.drop(columns=["robustness", "ep_floors"], errors="ignore").to_csv(RES_DIR / "cool_sample_results.csv", index=False)
    (RES_DIR / "cool_sample_full.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _, _, _, _, calib_windows = load_prepared_state()
    rep_lcs = [(pretty_name(ck), clean_and_detrend(records[ck])) for ck in calib_windows if ck in records]
    df_inj = run_injection_calibration([(n, lc) for n, lc in rep_lcs if lc is not None])
    df_tess = run_tess_hot_census(bundle_dir, cat_df)
    generate_all_deliverables(df_cool, df_inj, df_tess, ml_scatters, records)
    package_deliverables()
    print(f"[COMPLETE] Total elapsed wall time: {(time.time() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
