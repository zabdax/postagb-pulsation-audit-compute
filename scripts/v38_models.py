#!/usr/bin/env python3
"""v3.8 ladder extensions built on the frozen v3.7 likelihood core.

New models (both reuse the locked v3.7 band scaling s_b, jitter, offset prior
sigma_mu = 0.50 mag, Woodbury / celerite2 marginalization and Jacobians):

  M1H     Harmonic doublet + slow cubic baseline (7th ladder model).
          Nonlinear: P1, P2, jitter_b, s_{b>=1} (identical to M1).
          Linear (Eq. 1, analytically marginalized):
            per-band offsets                         sigma_mu    = 0.50 mag
            s_b cos/sin(w1 dt)                       sigma_w     = 0.25 mag
            s_b cos/sin(2 w1 dt)                     0.5 sigma_w = 0.125 mag
            s_b cos/sin(w2 dt)                       sigma_w     = 0.25 mag
            s_b cos/sin(2 w2 dt)                     0.5 sigma_w = 0.125 mag
            tau, tau^2, tau^3 (tau = dt / (T/2))     sigma_trend = 0.20 mag
          The cubic baseline is NOT multiplied by s_b by default: a slow
          circumstellar-extinction or calibration drift is additive in
          magnitudes, and the Harm.+cubic injection generator adds it unscaled.
          `trend_scaled=True` gives the s_b-scaled variant (both are verified
          against dense Cholesky in tests/test_v38_models.py).
          Same two-period analytical Occam correction as M1.

  M4_2OU  Two-component aperiodic (broken power-law) red noise:
          RealTerm(sig1^2, 1/rho1) + RealTerm(sig2^2, 1/rho2),
          log-uniform sig in [1e-3, 1] mag, ordered 1 <= rho1 < rho2 <= T_base
          (ordered unit-cube transform; the likelihood is invariant under the
          label swap, so the ordered prior gives the same evidence as the
          unordered one without the label-switching multimodality).
          Eq. (2) offset marginalization + (-sum ln s_b) Jacobian.

Nothing here modifies pipeline/ or results/v37/.
"""

import math
import os
import sys
from pathlib import Path

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import celerite2
import dynesty
import numpy as np
from celerite2 import terms
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "validation_v38_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
CFG = P37.CONFIG
DELIV_DIR = ROOT / "results" / "v37"


# ---------------------------------------------------------------------------
# Shared design-matrix / likelihood builders (used by the fits AND the tests)
# ---------------------------------------------------------------------------
def m1h_design(t, b_idx, nb, s_b, p1, p2, baseline, trend_scaled=False):
    """Return (X, prior_stds) for M1H: offsets + 2x(fund + 2nd harmonic) + cubic."""
    dt = t - 0.5 * (t.min() + t.max())
    tau = dt / max(0.5 * baseline, 1.0)
    s_vec = s_b[b_idx]
    w1, w2 = 2.0 * np.pi / p1, 2.0 * np.pi / p2
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    tr = s_vec if trend_scaled else np.ones_like(s_vec)
    basis = np.column_stack([
        s_vec * np.cos(w1 * dt), s_vec * np.sin(w1 * dt),
        s_vec * np.cos(2.0 * w1 * dt), s_vec * np.sin(2.0 * w1 * dt),
        s_vec * np.cos(w2 * dt), s_vec * np.sin(w2 * dt),
        s_vec * np.cos(2.0 * w2 * dt), s_vec * np.sin(2.0 * w2 * dt),
        tr * tau, tr * tau ** 2, tr * tau ** 3,
    ])
    sw = CFG["linear_prior_std"]
    st = CFG["trend_prior_std"]
    prior_stds = np.concatenate([
        np.full(nb, CFG["offset_prior_std"]),
        np.array([sw, sw, 0.5 * sw, 0.5 * sw, sw, sw, 0.5 * sw, 0.5 * sw, st, st, st]),
    ])
    return np.hstack([offset_cols, basis]), prior_stds


def m1h_loglike(y, err, t, b_idx, nb, jits, s_b, p1, p2, baseline, trend_scaled=False):
    X, prior_stds = m1h_design(t, b_idx, nb, s_b, p1, p2, baseline, trend_scaled)
    var_vec = err ** 2 + jits[b_idx] ** 2
    return P37.woodbury_marginal_loglike(y, var_vec, X, prior_stds)


def two_ou_kernel(sig1, rho1, sig2, rho2):
    return terms.RealTerm(a=sig1 ** 2, c=1.0 / rho1) + terms.RealTerm(a=sig2 ** 2, c=1.0 / rho2)


def gp_offset_loglike(kernel, t, y, err, b_idx, nb, jits, s_b):
    """Eq. (2): rescaled celerite2 GP + analytic offset marginalization + Jacobian."""
    s_vec = s_b[b_idx]
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    y_tilde = y / s_vec
    X_tilde = offset_cols / s_vec[:, None]
    var_tilde = (err ** 2 + jits[b_idx] ** 2) / (s_vec ** 2)
    jac = -float(np.sum(np.log(s_vec)))
    gp = celerite2.GaussianProcess(kernel, mean=0.0)
    gp.compute(t, diag=var_tilde)
    return P37.gp_marginal_offset_loglike(gp, y_tilde, X_tilde, CFG["offset_prior_std"], jac)


def ordered_pair_transform(u0, u1):
    """Map the unit square onto {0 <= v0 < v1 <= 1} with uniform density 2.

    v0 = min of two U(0,1) draws (CDF 1-(1-v)^2), v1 | v0 ~ U(v0, 1).
    """
    v0 = 1.0 - math.sqrt(1.0 - u0)
    v1 = v0 + (1.0 - v0) * u1
    return v0, v1


def _unpack(x, n_nl, nb):
    jits = np.asarray(x[n_nl:n_nl + nb])
    s_b = np.ones(nb)
    if nb > 1:
        s_b[1:] = x[n_nl + nb:]
    return jits, s_b


def _band_prior(u, x, n_nl, nb):
    jits, s_b = P37._unpack_band_params(u[n_nl:], nb)
    x[n_nl:n_nl + nb] = jits
    if nb > 1:
        x[n_nl + nb:] = s_b[1:]


def _finish(sampler, mc_limit):
    res = sampler.results
    eq, ess = P37._weighted_samples(res)
    lnz_raw = float(np.asarray(res.logz).flatten()[-1])
    lnz_err = float(np.asarray(res.logzerr).flatten()[-1])
    ncall = int(np.sum(res.ncall))
    return res, eq, ess, lnz_raw, lnz_err, ncall, bool(ncall >= mc_limit)


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------
def fit_m1h(lc, p1_lo, p1_hi, p2_lo, p2_hi, nlive, dlogz, maxcall, rstate,
            apply_occam=True, occam_ref=None, trend_scaled=False):
    """M1H with log-uniform P1 in [p1_lo,p1_hi], P2 in [p2_lo,p2_hi].

    The Occam term rescales each period window to the reference range
    occam_ref (default [p_min_cool, p_max_cool] = [15, 250] d), exactly as M1.
    """
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    pmin, pmax = occam_ref or (CFG["p_min_cool"], CFG["p_max_cool"])
    n_nl = 2
    ndim = n_nl + (2 * nb - 1)
    baseline = lc["baseline"]

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(math.log(p1_lo) + u[0] * math.log(p1_hi / p1_lo))
        x[1] = math.exp(math.log(p2_lo) + u[1] * math.log(p2_hi / p2_lo))
        _band_prior(u, x, n_nl, nb)
        return x

    def loglike(x):
        jits, s_b = _unpack(x, n_nl, nb)
        v = m1h_loglike(y, err, t, b_idx, nb, jits, s_b, x[0], x[1], baseline, trend_scaled)
        return v if np.isfinite(v) else -1e30

    sampler = dynesty.NestedSampler(loglike, prior_transform, ndim, nlive=nlive,
                                    sample="rslice", bound="multi", rstate=rstate)
    sampler.run_nested(dlogz=dlogz, maxcall=maxcall, print_progress=False)
    _, eq, ess, lnz_raw, lnz_err, ncall, hit = _finish(sampler, maxcall)
    occam = (P37.occam_log_volume(p1_lo, p1_hi, pmin, pmax)
             + P37.occam_log_volume(p2_lo, p2_hi, pmin, pmax)) if apply_occam else 0.0
    p1q = np.percentile(eq[:, 0], [2.5, 50.0, 97.5])
    p2q = np.percentile(eq[:, 1], [2.5, 50.0, 97.5])
    return {"lnz": lnz_raw + occam, "lnz_raw": lnz_raw, "lnz_err": lnz_err, "occam": occam,
            "ess": ess, "ncall": ncall, "hit_maxcall": hit,
            "P1_025": float(p1q[0]), "P1_50": float(p1q[1]), "P1_975": float(p1q[2]),
            "P2_025": float(p2q[0]), "P2_50": float(p2q[1]), "P2_975": float(p2q[2])}


def fit_m1h_seeded(lc, seeds, nlive, dlogz, maxcall, rstate, trend_scaled=False):
    frac, pmin, pmax = CFG["seed_window_frac"], CFG["p_min_cool"], CFG["p_max_cool"]
    p1_lo, p1_hi = max(pmin, seeds["p1"] * (1 - frac)), min(pmax, seeds["p1"] * (1 + frac))
    p2_lo, p2_hi = max(pmin, seeds["p2"] * (1 - frac)), min(pmax, seeds["p2"] * (1 + frac))
    return fit_m1h(lc, p1_lo, p1_hi, p2_lo, p2_hi, nlive, dlogz, maxcall, rstate,
                   apply_occam=True, trend_scaled=trend_scaled)


def fit_m4_2ou(lc, nlive, dlogz, maxcall, rstate):
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    lo_sig, hi_sig = math.log(CFG["sigma_bounds"][0]), math.log(CFG["sigma_bounds"][1])
    lo_rho, hi_rho = math.log(1.0), math.log(lc["baseline"])
    n_nl = 4
    ndim = n_nl + (2 * nb - 1)

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(lo_sig + u[0] * (hi_sig - lo_sig))
        x[2] = math.exp(lo_sig + u[2] * (hi_sig - lo_sig))
        v1, v2 = ordered_pair_transform(u[1], u[3])
        x[1] = math.exp(lo_rho + v1 * (hi_rho - lo_rho))
        x[3] = math.exp(lo_rho + v2 * (hi_rho - lo_rho))
        _band_prior(u, x, n_nl, nb)
        return x

    def loglike(x):
        jits, s_b = _unpack(x, n_nl, nb)
        try:
            v = gp_offset_loglike(two_ou_kernel(x[0], x[1], x[2], x[3]), t, y, err, b_idx, nb, jits, s_b)
            return v if np.isfinite(v) else -1e30
        except Exception:
            return -1e30

    sampler = dynesty.NestedSampler(loglike, prior_transform, ndim, nlive=nlive,
                                    sample="rslice", bound="multi", rstate=rstate)
    sampler.run_nested(dlogz=dlogz, maxcall=maxcall, print_progress=False)
    _, eq, ess, lnz, lnz_err, ncall, hit = _finish(sampler, maxcall)
    med = np.median(eq[:, :4], axis=0)
    return {"lnz": lnz, "lnz_err": lnz_err, "ess": ess, "ncall": ncall, "hit_maxcall": hit,
            "sig1_50": float(med[0]), "rho1_50": float(med[1]),
            "sig2_50": float(med[2]), "rho2_50": float(med[3])}


def fit_gp_unguided(lc, model_name, p1_lo, p1_hi, nlive, dlogz, maxcall, rstate):
    """Locked v3.7 M2 (SHO, truncnorm kappa prior) / M4 (Matern-3/2) with a free P1 window.

    No Occam rescaling is applied: with [p1_lo, p1_hi] = [15, 250] d the prior
    already spans the full reference range.
    """
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    lo_sig, hi_sig = math.log(CFG["sigma_bounds"][0]), math.log(CFG["sigma_bounds"][1])
    tn_k = truncnorm(0.0, CFG["kappa_max"] / CFG["kappa_sigma"], loc=0.0, scale=CFG["kappa_sigma"])
    n_nl = 3 if model_name == "M2" else 2
    ndim = n_nl + (2 * nb - 1)
    lo_rho4, hi_rho4 = math.log(1.0), math.log(max(lc["baseline"], 100.0))

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(lo_sig + u[0] * (hi_sig - lo_sig))
        if model_name == "M2":
            x[1] = math.exp(math.log(p1_lo) + u[1] * math.log(p1_hi / p1_lo))
            x[2] = float(tn_k.ppf(np.clip(u[2], 1e-9, 1.0 - 1e-9)))
        else:
            x[1] = math.exp(lo_rho4 + u[1] * (hi_rho4 - lo_rho4))
        _band_prior(u, x, n_nl, nb)
        return x

    def loglike(x):
        jits, s_b = _unpack(x, n_nl, nb)
        try:
            kern = (terms.SHOTerm(sigma=x[0], rho=x[1], Q=1.0 / max(x[2], 1e-6)) if model_name == "M2"
                    else terms.Matern32Term(sigma=x[0], rho=x[1]))
            v = gp_offset_loglike(kern, t, y, err, b_idx, nb, jits, s_b)
            return v if np.isfinite(v) else -1e30
        except Exception:
            return -1e30

    sampler = dynesty.NestedSampler(loglike, prior_transform, ndim, nlive=nlive,
                                    sample="rslice", bound="multi", rstate=rstate)
    sampler.run_nested(dlogz=dlogz, maxcall=maxcall, print_progress=False)
    _, eq, ess, lnz, lnz_err, ncall, hit = _finish(sampler, maxcall)
    s = np.percentile(eq[:, 0], [2.5, 50.0, 97.5])
    out = {"lnz": lnz, "lnz_err": lnz_err, "ess": ess, "ncall": ncall, "hit_maxcall": hit,
           "sigma_025": float(s[0]), "sigma_50": float(s[1]), "sigma_975": float(s[2])}
    if model_name == "M2":
        p = np.percentile(eq[:, 1], [2.5, 50.0, 97.5])
        q = 1.0 / np.clip(eq[:, 2], 1e-6, None)
        qq = np.percentile(q, [2.5, 50.0, 95.0, 97.5])
        out.update({"P1_025": float(p[0]), "P1_50": float(p[1]), "P1_975": float(p[2]),
                    "Q_025": float(qq[0]), "Q_50": float(qq[1]), "Q_95": float(qq[2]), "Q_975": float(qq[3]),
                    "p1_samples": eq[:, 1]})
    return out


def load_locked_lc(canon, detrend_mode):
    import pandas as pd
    raw_df = pd.read_parquet(DELIV_DIR / "prepared" / "cool_lcs" / f"{canon}.parquet")
    return P37.clean_and_detrend(raw_df, mode=detrend_mode)
