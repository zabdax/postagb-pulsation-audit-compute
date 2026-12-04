"""Independent first-principles verification of Pipeline v3.7 likelihoods, priors,
Occam volume corrections, profile-likelihood constants, and manuscript parity.

Audits the frozen v3.7 code in pipeline/kaggle_q1_postagb_pipeline_v37.py
without modifying pipeline/, results/v37/, or paper/.

The frozen stress-audit directory results/validation_v37_stress/ is read-only:
re-run artifacts are written to results/test_artifacts_v37/ and the dense
|Pdot|_95 profile is asserted equal to the frozen profile_pdot_constant_check.csv.
"""

import json
import math
import os
import re
import sys
from pathlib import Path

# Prevent OpenBLAS/MKL thread oversubscription during test execution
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
import pytest
from celerite2 import terms
from numpy.polynomial.hermite_e import hermegauss
from scipy.integrate import quad
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, multivariate_normal

ROOT = Path(__file__).resolve().parents[1]
DELIV_DIR = (
    ROOT / "results" / "cloud_deliverables_v37"
    if (ROOT / "results" / "cloud_deliverables_v37").exists()
    else ROOT / "results" / "v37"
)
PAPER_DIR = ROOT / "paper"
STRESS_DIR = ROOT / "results" / "validation_v37_stress"  # frozen, read-only
OUT_DIR = ROOT / "results" / "test_artifacts_v37"  # re-run artifacts
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _import_v37_pipeline():
    """Import locked v3.7 pipeline while keeping its side-effect cwd inside validation_v37_stress."""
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


P37 = _import_v37_pipeline()


def dense_mvn_logpdf(y: np.ndarray, cov: np.ndarray) -> float:
    """Independent dense multivariate normal log-likelihood N(y | 0, cov) via Cholesky."""
    n = len(y)
    L, lower = cho_factor(cov, lower=True, check_finite=True)
    alpha = cho_solve((L, lower), y, check_finite=True)
    quad = float(np.dot(y, alpha))
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    return -0.5 * (quad + logdet + n * math.log(2.0 * math.pi))


def sho_kernel_matrix_first_principles(t: np.ndarray, sigma: float, rho: float, Q: float, eps: float = 1e-5) -> np.ndarray:
    """Analytical celerite SHOTerm(sigma, rho, Q) covariance matrix from first principles."""
    tau = np.abs(t[:, None] - t[None, :])
    w0 = 2.0 * math.pi / rho
    S0 = (sigma ** 2) / (w0 * Q)
    if Q >= 0.5:
        f = math.sqrt(max(4.0 * Q * Q - 1.0, eps))
        a = S0 * w0 * Q
        b = a / f
        c = 0.5 * w0 / Q
        d = c * f
        return np.exp(-c * tau) * (a * np.cos(d * tau) + b * np.sin(d * tau))
    else:
        f = math.sqrt(max(1.0 - 4.0 * Q * Q, eps))
        a1 = 0.5 * S0 * w0 * Q * (1.0 + 1.0 / f)
        a2 = 0.5 * S0 * w0 * Q * (1.0 - 1.0 / f)
        c1 = 0.5 * w0 / Q * (1.0 - f)
        c2 = 0.5 * w0 / Q * (1.0 + f)
        return a1 * np.exp(-c1 * tau) + a2 * np.exp(-c2 * tau)


def matern32_celerite_matrix_first_principles(t: np.ndarray, sigma: float, rho: float, eps: float = 0.01) -> np.ndarray:
    """Analytical celerite2 Matern32Term covariance matrix matching its get_coefficients()."""
    tau = np.abs(t[:, None] - t[None, :])
    w0 = math.sqrt(3.0) / rho
    # celerite2 Matern32Term uses ComplexTerm(a = sigma^2, b = w0*sigma^2/eps, c = w0, d = eps)
    a = sigma ** 2
    b = w0 * (sigma ** 2) / eps
    return np.exp(-w0 * tau) * (a * np.cos(eps * tau) + b * np.sin(eps * tau))


def make_synthetic_multiband(seed: int = 20261204, n_obs: int = 120):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, 2800.0, size=n_obs))
    # Ensure strictly distinct timestamps
    for i in range(1, n_obs):
        if t[i] <= t[i - 1] + 1e-3:
            t[i] = t[i - 1] + 1e-3
    b_idx = rng.integers(0, 3, size=n_obs)
    # Guarantee all 3 bands are present
    b_idx[:3] = [0, 1, 2]
    err = rng.uniform(0.015, 0.065, size=n_obs)
    s_b = np.array([1.0, 0.73, 1.24])
    jits = np.array([0.019, 0.031, 0.012])
    y = (
        0.08 * s_b[b_idx] * np.cos(2.0 * np.pi * t / 78.5)
        + np.array([0.04, -0.07, 0.03])[b_idx]
        + rng.normal(0.0, np.hypot(err, jits[b_idx]))
    )
    return t, y, err, b_idx, s_b, jits


def test_woodbury_eq1_dense_equivalence():
    """Verify Woodbury Eq. (1) matches exact dense N(y | 0, D + X Lambda X^T) to < 1e-10 across M0, M1, M1_AM, M3."""
    t, y, err, b_idx, s_b, jits = make_synthetic_multiband(seed=101, n_obs=120)
    nb = 3
    dt = t - 0.5 * (t.min() + t.max())
    baseline = float(t.max() - t.min())
    t_norm = dt / max(0.5 * baseline, 1.0)

    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    offset_stds = np.full(nb, P37.CONFIG["offset_prior_std"])
    s0 = P37.CONFIG["linear_prior_std"]
    trend_std = P37.CONFIG["trend_prior_std"]

    s_vec = s_b[b_idx]
    var_vec = err ** 2 + jits[b_idx] ** 2
    D = np.diag(var_vec)

    rng = np.random.default_rng(102)
    max_abs_err = 0.0
    per_model_err = {}

    for model_name in ("M0", "M1", "M1_AM", "M3"):
        model_max = 0.0
        for _ in range(5):
            p1 = float(rng.uniform(40.0, 140.0))
            p2 = float(rng.uniform(40.0, 140.0))
            pdot = float(rng.uniform(-1.5, 1.5))
            w1 = 2.0 * np.pi / p1
            w2 = 2.0 * np.pi / p2

            if model_name == "M0":
                basis = np.column_stack([
                    s_vec * np.cos(w1 * dt),
                    s_vec * np.sin(w1 * dt),
                    s_vec * np.cos(2.0 * w1 * dt),
                    s_vec * np.sin(2.0 * w1 * dt),
                ])
                b_stds = np.full(4, s0)
            elif model_name == "M1":
                basis = np.column_stack([
                    s_vec * np.cos(w1 * dt),
                    s_vec * np.sin(w1 * dt),
                    s_vec * np.cos(w2 * dt),
                    s_vec * np.sin(w2 * dt),
                ])
                b_stds = np.full(4, s0)
            elif model_name == "M1_AM":
                basis = np.column_stack([
                    s_vec * np.cos(w1 * dt),
                    s_vec * np.sin(w1 * dt),
                    s_vec * t_norm * np.cos(w1 * dt),
                    s_vec * t_norm * np.sin(w1 * dt),
                    s_vec * (t_norm ** 2) * np.cos(w1 * dt),
                    s_vec * (t_norm ** 2) * np.sin(w1 * dt),
                    s_vec * np.cos(w2 * dt),
                    s_vec * np.sin(w2 * dt),
                ])
                b_stds = np.array([s0, s0, 0.5 * s0, 0.5 * s0, 0.5 * s0, 0.5 * s0, s0, s0])
            else:
                fdot = -(pdot / 365.25) / (p1 * p1)
                ph = 2.0 * np.pi * (dt / p1 + 0.5 * fdot * dt * dt)
                basis = np.column_stack([s_vec * t_norm, s_vec * np.cos(ph), s_vec * np.sin(ph)])
                b_stds = np.array([trend_std, s0, s0])

            X = np.hstack([offset_cols, basis])
            prior_stds = np.concatenate([offset_stds, b_stds])
            Lambda = np.diag(prior_stds ** 2)
            C_dense = D + X @ Lambda @ X.T

            ll_dense = dense_mvn_logpdf(y, C_dense)
            ll_scipy = float(multivariate_normal.logpdf(y, mean=np.zeros_like(y), cov=C_dense))
            ll_woodbury = P37.woodbury_marginal_loglike(y, var_vec, X, prior_stds)

            err_w = abs(ll_woodbury - ll_dense)
            err_sp = abs(ll_woodbury - ll_scipy)
            model_max = max(model_max, err_w)
            max_abs_err = max(max_abs_err, model_max)
            assert err_w < 1e-10, f"{model_name} Woodbury vs dense Cholesky error {err_w}"
            assert err_sp < 1e-8, f"{model_name} Woodbury vs scipy MVN error {err_sp}"

        per_model_err[model_name] = model_max

    (OUT_DIR / "audit1_eq1_errors.json").write_text(json.dumps(per_model_err, indent=2), encoding="utf-8")
    assert max_abs_err < 1e-10


def test_gp_eq2_dense_equivalence():
    """Verify rescaled celerite2 + offset marginalization + Jacobian Eq. (2) matches dense C_obs to < 1e-10."""
    t, y, err, b_idx, s_b, jits = make_synthetic_multiband(seed=202, n_obs=120)
    nb = 3
    sigma_mu = P37.CONFIG["offset_prior_std"]
    X_band = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])

    s_vec = s_b[b_idx]
    S = np.diag(s_vec)
    var_vec = err ** 2 + jits[b_idx] ** 2
    D = np.diag(var_vec)

    y_tilde = y / s_vec
    X_tilde = X_band / s_vec[:, None]
    var_tilde = var_vec / (s_vec ** 2)
    jac = -float(np.sum(np.log(s_vec)))

    # Test SHOTerm across underdamped, near-critical, and overdamped Q
    gp_errs = {"SHOTerm": {}, "Matern32Term": {}}
    for sig, rho, Q in [
        (0.055, 75.2, 3.8),
        (0.11, 130.0, 0.52),
        (0.032, 48.0, 12.5),
        (0.08, 90.0, 0.35),
    ]:
        K_fp = sho_kernel_matrix_first_principles(t, sig, rho, Q)
        kernel = terms.SHOTerm(sigma=sig, rho=rho, Q=Q)
        K_cel = kernel.get_value(t[:, None] - t[None, :])
        assert np.max(np.abs(K_fp - K_cel)) < 1e-12

        C_obs = S @ K_fp @ S + D + (sigma_mu ** 2) * (X_band @ X_band.T)
        ll_dense = dense_mvn_logpdf(y, C_obs)
        ll_scipy = float(multivariate_normal.logpdf(y, mean=np.zeros_like(y), cov=C_obs))

        gp = celerite2.GaussianProcess(kernel, mean=0.0)
        gp.compute(t, diag=var_tilde)
        ll_pipe = P37.gp_marginal_offset_loglike(gp, y_tilde, X_tilde, sigma_mu, jac)

        err_d = abs(ll_pipe - ll_dense)
        gp_errs["SHOTerm"][f"Q={Q}"] = err_d
        assert err_d < 1e-10
        assert abs(ll_pipe - ll_scipy) < 1e-8

    # Test Matern32Term across multiple timescales
    for sig, rho in [(0.09, 25.0), (0.22, 180.0), (0.04, 650.0)]:
        K_fp = matern32_celerite_matrix_first_principles(t, sig, rho)
        kernel = terms.Matern32Term(sigma=sig, rho=rho)
        K_cel = kernel.get_value(t[:, None] - t[None, :])
        assert np.max(np.abs(K_fp - K_cel)) < 1e-12

        C_obs = S @ K_fp @ S + D + (sigma_mu ** 2) * (X_band @ X_band.T)
        ll_dense = dense_mvn_logpdf(y, C_obs)
        ll_scipy = float(multivariate_normal.logpdf(y, mean=np.zeros_like(y), cov=C_obs))

        gp = celerite2.GaussianProcess(kernel, mean=0.0)
        gp.compute(t, diag=var_tilde)
        ll_pipe = P37.gp_marginal_offset_loglike(gp, y_tilde, X_tilde, sigma_mu, jac)

        err_d = abs(ll_pipe - ll_dense)
        gp_errs["Matern32Term"][f"rho={rho}"] = err_d
        assert err_d < 1e-10
        assert abs(ll_pipe - ll_scipy) < 1e-8

    (OUT_DIR / "audit1_eq2_errors.json").write_text(json.dumps(gp_errs, indent=2), encoding="utf-8")


def test_prior_parity_and_occam_sign_bruteforce():
    """Brute-force 1D/2D numerical integration verifying offset prior parity and Occam sign/multiplicity."""
    # 1. Per-band offset prior parity via 2D Gauss-Hermite quadrature on toy 2-band light curve
    rng = np.random.default_rng(303)
    n_toy = 16
    t = np.sort(rng.uniform(0.0, 500.0, size=n_toy))
    b_idx = np.array([0] * 8 + [1] * 8)
    err = rng.uniform(0.02, 0.06, size=n_toy)
    s_b = np.array([1.0, 0.77])
    jits = np.array([0.02, 0.03])
    s_vec = s_b[b_idx]
    var_vec = err ** 2 + jits[b_idx] ** 2
    y = np.where(b_idx == 0, 0.14, -0.19) + rng.normal(0.0, 0.05, size=n_toy)
    X_band = np.column_stack([(b_idx == b).astype(float) for b in range(2)])

    # Brute-force 2D adaptive quadrature over (mu_0, mu_1) in R^2 via standardized u_b = (mu_b - mu_hat_b) / s_post_b
    def _log_integral_2d_mu(log_cond_fn, sigma_mu, mu_hat, s_post):
        # Verify domain [-16, 16] in posterior sigma captures > 1 - 1e-50 of mass; integrate brute-force on physical coordinates
        u_lo, u_hi = -16.0, 16.0
        peak_log = log_cond_fn(mu_hat[0], mu_hat[1]) - float(
            np.sum(0.5 * (mu_hat / sigma_mu) ** 2 + math.log(math.sqrt(2.0 * math.pi) * sigma_mu))
        )

        def _inner(u0):
            mu0 = float(mu_hat[0] + u0 * s_post[0])

            def _f1(u1):
                mu1 = float(mu_hat[1] + u1 * s_post[1])
                lp = -0.5 * ((mu0 / sigma_mu) ** 2 + (mu1 / sigma_mu) ** 2) - 2.0 * math.log(
                    math.sqrt(2.0 * math.pi) * sigma_mu
                )
                return math.exp(log_cond_fn(mu0, mu1) + lp - peak_log)

            val, _ = quad(_f1, u_lo, u_hi, points=[-4.0, 0.0, 4.0], epsabs=1e-13, epsrel=1e-12, limit=200)
            return val

        outer_val, _ = quad(_inner, u_lo, u_hi, points=[-4.0, 0.0, 4.0], epsabs=1e-13, epsrel=1e-12, limit=200)
        return peak_log + math.log(outer_val * float(s_post[0] * s_post[1]))

    parity_records = []
    for sigma_mu in (0.15, 0.50, 1.25):
        # 1a. Pure-offset linear model vs zero-signal GP model (zero hidden constant offset)
        ll_lin_only = P37.woodbury_marginal_loglike(y, var_vec, X_band, np.full(2, sigma_mu))

        gp_zero = celerite2.GaussianProcess(terms.SHOTerm(sigma=1e-13, rho=60.0, Q=2.0), mean=0.0)
        gp_zero.compute(t, diag=var_vec / (s_vec ** 2))
        ll_gp_zero = P37.gp_marginal_offset_loglike(
            gp_zero, y / s_vec, X_band / s_vec[:, None], sigma_mu, -float(np.sum(np.log(s_vec)))
        )
        assert abs(ll_lin_only - ll_gp_zero) < 1e-10

        # Brute-force 2D integral for pure-offset linear model
        mu_hat_lin = np.array([
            float(np.sum(y[:8] / var_vec[:8]) / np.sum(1.0 / var_vec[:8])),
            float(np.sum(y[8:] / var_vec[8:]) / np.sum(1.0 / var_vec[8:])),
        ])
        s_post_lin = np.array([
            1.0 / math.sqrt(float(np.sum(1.0 / var_vec[:8]))),
            1.0 / math.sqrt(float(np.sum(1.0 / var_vec[8:]))),
        ])

        def _log_cond_lin(mu0, mu1):
            res = y - X_band @ np.array([mu0, mu1])
            return -0.5 * float(np.sum((res ** 2) / var_vec + np.log(2.0 * np.pi * var_vec)))

        ll_quad_lin = _log_integral_2d_mu(_log_cond_lin, sigma_mu, mu_hat_lin, s_post_lin)
        assert abs(ll_quad_lin - ll_lin_only) < 1e-10

        # 1b. Nonzero SHOTerm GP brute-force 2D integration over (mu_0, mu_1)
        kernel = terms.SHOTerm(sigma=0.08, rho=70.0, Q=2.5)
        K_obs = np.diag(s_vec) @ kernel.get_value(t[:, None] - t[None, :]) @ np.diag(s_vec) + np.diag(var_vec)
        L_k, low_k = cho_factor(K_obs, lower=True)
        logdet_k = 2.0 * float(np.sum(np.log(np.diag(L_k))))
        prec_X = cho_solve((L_k, low_k), X_band)
        mu_hat_gp = np.linalg.solve(X_band.T @ prec_X + (1.0 / sigma_mu ** 2) * np.eye(2), X_band.T @ cho_solve((L_k, low_k), y))
        s_post_gp = 1.0 / np.sqrt(np.diag(X_band.T @ prec_X))

        def _log_cond_gp(mu0, mu1):
            res = y - X_band @ np.array([mu0, mu1])
            alpha = cho_solve((L_k, low_k), res)
            return -0.5 * (float(np.dot(res, alpha)) + logdet_k + n_toy * math.log(2.0 * math.pi))

        ll_quad_gp = _log_integral_2d_mu(_log_cond_gp, sigma_mu, mu_hat_gp, s_post_gp)

        gp = celerite2.GaussianProcess(kernel, mean=0.0)
        gp.compute(t, diag=var_vec / (s_vec ** 2))
        ll_pipe_gp = P37.gp_marginal_offset_loglike(
            gp, y / s_vec, X_band / s_vec[:, None], sigma_mu, -float(np.sum(np.log(s_vec)))
        )
        assert abs(ll_quad_gp - ll_pipe_gp) < 1e-10
        parity_records.append({
            "sigma_mu": sigma_mu,
            "lin_vs_gp_zero_err": abs(ll_lin_only - ll_gp_zero),
            "quad_vs_woodbury_err": abs(ll_quad_lin - ll_lin_only),
            "quad_vs_gp_err": abs(ll_quad_gp - ll_pipe_gp),
        })

    # 2. Occam prior-volume sign & brute-force integration audit (1D and 2D)
    pmin, pmax = P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"]  # 15.0, 250.0
    # Toy strongly peaked 1D case (M0 at P1=140d so 2*P1=280>250, plus M2 SHOTerm at P1=80d)
    p1_true, p2_true = 140.0, 175.0
    p1_lo, p1_hi = p1_true * 0.97, p1_true * 1.03
    p2_lo, p2_hi = p2_true * 0.97, p2_true * 1.03

    occ1 = P37.occam_log_volume(p1_lo, p1_hi, pmin, pmax)
    occ2 = P37.occam_log_volume(p2_lo, p2_hi, pmin, pmax)
    assert occ1 < 0.0 and occ2 < 0.0
    assert abs(occ1 - math.log(math.log(1.03 / 0.97) / math.log(250.0 / 15.0))) < 1e-14

    rng_1d = np.random.default_rng(777)
    t1d = np.sort(rng_1d.uniform(0.0, 3000.0, size=180))
    err1d = np.full_like(t1d, 0.015)
    y1d = 0.20 * np.cos(2.0 * np.pi * (t1d - 1500.0) / p1_true)
    dt1d = t1d - 1500.0
    X_off1 = np.ones((len(t1d), 1))

    def _ll_m0_1d(p):
        w = 2.0 * np.pi / p
        X = np.hstack([
            X_off1,
            np.column_stack([np.cos(w * dt1d), np.sin(w * dt1d), np.cos(2 * w * dt1d), np.sin(2 * w * dt1d)]),
        ])
        stds = np.array([0.5, 0.25, 0.25, 0.25, 0.25])
        return P37.woodbury_marginal_loglike(y1d, err1d ** 2, X, stds)

    def _log_trapz_uniform_lnp(lnp_grid, log_vals):
        m = float(np.max(log_vals))
        integrand = np.exp(log_vals - m)
        val = float(np.trapezoid(integrand, lnp_grid)) / (lnp_grid[-1] - lnp_grid[0])
        return m + math.log(val)

    # Full-range 1D integral over [15, 250] vs restricted [p1_lo, p1_hi] + Occam
    # Dense grid covering full [15, 250] ensuring peak at 80 d is densely resolved
    lnp_full = np.unique(
        np.concatenate([
            np.linspace(math.log(pmin), math.log(p1_lo), 800),
            np.linspace(math.log(p1_lo), math.log(p1_hi), 600),
            np.linspace(math.log(p1_hi), math.log(pmax), 800),
        ])
    )
    ll_full = np.array([_ll_m0_1d(math.exp(lp)) for lp in lnp_full])
    lnz_full_1d = _log_trapz_uniform_lnp(lnp_full, ll_full)

    lnp_win = np.linspace(math.log(p1_lo), math.log(p1_hi), 600)
    ll_win = np.array([_ll_m0_1d(math.exp(lp)) for lp in lnp_win])
    lnz_win_1d = _log_trapz_uniform_lnp(lnp_win, ll_win)
    assert abs((lnz_win_1d + occ1) - lnz_full_1d) < 1e-6

    # Toy 2D case (M1_AM with distinct amplitudes so P1 and P2 are non-exchangeable)
    t_norm1d = dt1d / 1500.0
    y2d = (
        0.22 * (1.0 + 0.3 * t_norm1d) * np.cos(2.0 * np.pi * dt1d / p1_true)
        + 0.14 * np.cos(2.0 * np.pi * dt1d / p2_true)
    )

    def _ll_m1am_2d(p1, p2):
        w1, w2 = 2.0 * np.pi / p1, 2.0 * np.pi / p2
        X = np.hstack([
            X_off1,
            np.column_stack([
                np.cos(w1 * dt1d),
                np.sin(w1 * dt1d),
                t_norm1d * np.cos(w1 * dt1d),
                t_norm1d * np.sin(w1 * dt1d),
                (t_norm1d ** 2) * np.cos(w1 * dt1d),
                (t_norm1d ** 2) * np.sin(w1 * dt1d),
                np.cos(w2 * dt1d),
                np.sin(w2 * dt1d),
            ]),
        ])
        s0 = 0.25
        stds = np.array([0.5, s0, s0, 0.5 * s0, 0.5 * s0, 0.5 * s0, 0.5 * s0, s0, s0])
        return P37.woodbury_marginal_loglike(y2d, err1d ** 2, X, stds)

    # Evaluate 2D integral on restricted box [p1_lo, p1_hi] x [p2_lo, p2_hi] vs wider box [115, 160] x [162, 200]
    # (wide box keeps P1 < P2 separated while having a distinct volume ratio, verifying 2x multiplicity!)
    g1_w = np.linspace(math.log(p1_lo), math.log(p1_hi), 35)
    g2_w = np.linspace(math.log(p2_lo), math.log(p2_hi), 35)
    Z_box_win = np.array([[_ll_m1am_2d(math.exp(a), math.exp(b)) for b in g2_w] for a in g1_w])
    m2w = float(np.max(Z_box_win))
    int_win_2d = np.trapezoid(np.trapezoid(np.exp(Z_box_win - m2w), g2_w, axis=1), g1_w, axis=0)
    lnz_win_2d = m2w + math.log(int_win_2d / ((g1_w[-1] - g1_w[0]) * (g2_w[-1] - g2_w[0])))

    g1_wide = np.unique(np.concatenate([np.linspace(math.log(115.0), math.log(p1_lo), 25), g1_w, np.linspace(math.log(p1_hi), math.log(160.0), 25)]))
    g2_wide = np.unique(np.concatenate([np.linspace(math.log(162.0), math.log(p2_lo), 25), g2_w, np.linspace(math.log(p2_hi), math.log(200.0), 25)]))
    Z_box_wide = np.array([[_ll_m1am_2d(math.exp(a), math.exp(b)) for b in g2_wide] for a in g1_wide])
    m2b = float(np.max(Z_box_wide))
    int_wide_2d = np.trapezoid(np.trapezoid(np.exp(Z_box_wide - m2b), g2_wide, axis=1), g1_wide, axis=0)
    lnz_wide_2d = m2b + math.log(int_wide_2d / ((g1_wide[-1] - g1_wide[0]) * (g2_wide[-1] - g2_wide[0])))

    occ_2d_exact = P37.occam_log_volume(p1_lo, p1_hi, 115.0, 160.0) + P37.occam_log_volume(p2_lo, p2_hi, 162.0, 200.0)
    assert abs((lnz_win_2d + occ_2d_exact) - lnz_wide_2d) < 1e-6

    # 3. Verify exact Occam multiplicity returned by pipeline fit functions for M0, M1, M1_AM, M2, M3, M4
    lc_toy = {
        "t": t1d[:60],
        "y": y2d[:60],
        "err": err1d[:60],
        "b_idx": np.zeros(60, dtype=int),
        "bands": ["V"],
        "n_bands": 1,
        "baseline": float(t1d[59] - t1d[0]),
        "n_obs": 60,
    }
    seeds_toy = {"p1": p1_true, "p2": p2_true, "amp1": 0.22, "amp2": 0.14, "ratio": p2_true / p1_true}
    expected_occ = {
        "M0": occ1,
        "M1": occ1 + occ2,
        "M1_AM": occ1 + occ2,
        "M2": occ1,
        "M3": occ1,
        "M4": 0.0,
    }
    rstate = np.random.default_rng(42)
    for mname in ("M0", "M1", "M1_AM", "M3"):
        out = P37.fit_linear_or_chirp_model(lc_toy, seeds_toy, mname, nlive=35, dlogz=1.5, rstate=rstate, maxcall=10000)
        assert abs(out["occam"] - expected_occ[mname]) < 1e-12
        assert abs((out["lnz"] - out["lnz_raw"]) - expected_occ[mname]) < 1e-12
    for mname in ("M2", "M4"):
        out = P37.fit_gp_model(lc_toy, seeds_toy, mname, False, nlive=35, dlogz=1.5, rstate=rstate, maxcall=10000)
        assert abs(out["occam"] - expected_occ[mname]) < 1e-12
        assert abs((out["lnz"] - out["lnz_raw"]) - expected_occ[mname]) < 1e-12

    (OUT_DIR / "audit1_prior_occam_errors.json").write_text(
        json.dumps({
            "offset_parity": parity_records,
            "occam_1d_err": abs((lnz_win_1d + occ1) - lnz_full_1d),
            "occam_2d_err": abs((lnz_win_2d + occ_2d_exact) - lnz_wide_2d),
            "occam_1x_value": occ1,
            "occam_2x_value": occ1 + occ2,
        }, indent=2),
        encoding="utf-8",
    )


def test_profile_pdot_ul95_constant_and_table3_impact():
    """Inspect 1.9205 vs exact 0.5*chi2(0.95, 1) = 1.9207294 across all 12 cool stars."""
    exact_thresh = 0.5 * float(chi2.ppf(0.95, df=1))
    assert abs(exact_thresh - 1.920729410347062) < 1e-12
    v37_thresh = 1.9205
    assert abs(exact_thresh - v37_thresh) < 2.5e-4

    cool_df = pd.read_csv(DELIV_DIR / "results" / "cool_sample_results.csv")
    rows = []
    any_3dp_change_grid = False

    for _, r in cool_df.iterrows():
        canon = r["canon"]
        lc_raw = pd.read_parquet(DELIV_DIR / "prepared" / "cool_lcs" / f"{canon}.parquet")
        lc = P37.clean_and_detrend(lc_raw, mode=r["detrend_used"])
        t, y, err = lc["t"], lc["y"], lc["err"]
        p0 = float(r["p1"])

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

        # Exact v3.7 121-point log grid
        grid = np.concatenate([
            -np.geomspace(2.0, P37.CONFIG["pdot_profile_min"], 60),
            [0.0],
            np.geomspace(P37.CONFIG["pdot_profile_min"], 2.0, 60),
        ])
        nlls = np.array([_nll(g) for g in grid])
        min_nll = float(np.min(nlls))

        in_v37 = grid[nlls <= min_nll + v37_thresh]
        in_exact = grid[nlls <= min_nll + exact_thresh]
        ul_v37_grid = float(np.max(np.abs(in_v37))) if len(in_v37) else 2.0
        ul_exact_grid = float(np.max(np.abs(in_exact))) if len(in_exact) else 2.0

        # Check exact reproduction of locked cool_sample_results.csv
        assert abs(ul_v37_grid - float(r["pdot_ul95_dpyr"])) < 1e-12

        if f"{ul_v37_grid:.3f}" != f"{ul_exact_grid:.3f}":
            any_3dp_change_grid = True

        # Also evaluate a dense 2001-point continuous profile in [-2, +2] to inspect grid quantization
        dense_grid = np.linspace(-2.0, 2.0, 2001)
        dense_nlls = np.array([_nll(g) for g in dense_grid])
        dense_min = float(np.min(dense_nlls))
        dense_in_v37 = dense_grid[dense_nlls <= dense_min + v37_thresh]
        dense_in_exact = dense_grid[dense_nlls <= dense_min + exact_thresh]

        rows.append({
            "canon": canon,
            "target": r["target"],
            "p1": p0,
            "pdot_mle_dpyr": P37.fit_chirp_mle_pdot(t, y, err, p0)[0],
            "grid_lo_v37": float(np.min(in_v37)),
            "grid_hi_v37": float(np.max(in_v37)),
            "grid_ul95_v37": ul_v37_grid,
            "grid_ul95_exact": ul_exact_grid,
            "grid_3dp_match": f"{ul_v37_grid:.3f}" == f"{ul_exact_grid:.3f}",
            "dense_lo_v37": float(np.min(dense_in_v37)),
            "dense_hi_v37": float(np.max(dense_in_v37)),
            "dense_ul95_v37": float(np.max(np.abs(dense_in_v37))),
            "dense_ul95_exact": float(np.max(np.abs(dense_in_exact))),
            "dense_3dp_match": f"{float(np.max(np.abs(dense_in_v37))):.3f}" == f"{float(np.max(np.abs(dense_in_exact))):.3f}",
        })

    rerun = pd.DataFrame(rows)
    rerun.to_csv(OUT_DIR / "profile_pdot_constant_check.csv", index=False)
    assert not any_3dp_change_grid, "1.9205 -> 1.92073 changed a Table 3 grid value at 3 d.p.!"

    # The frozen dense profile used by Table 3 must be reproduced exactly.
    frozen = pd.read_csv(STRESS_DIR / "profile_pdot_constant_check.csv").set_index("canon")
    rerun = rerun.set_index("canon")
    for col in ("grid_ul95_v37", "dense_lo_v37", "dense_hi_v37", "dense_ul95_v37", "dense_ul95_exact"):
        assert np.allclose(rerun[col], frozen.loc[rerun.index, col], rtol=0, atol=1e-12), col


def test_table_and_macro_parity():
    """Independently recompute the 87 v3.7 macros and all cells of Tables 1-4 and assert 0 discrepancies.

    |Pdot|_95 (Table 3 and the three drift macros) is taken from the frozen dense
    2001-point profile (dense_ul95_exact) instead of the superseded 121-point grid.
    """
    cool = pd.read_csv(DELIV_DIR / "results" / "cool_sample_results.csv")
    dense = pd.read_csv(STRESS_DIR / "profile_pdot_constant_check.csv").set_index("canon")
    assert np.allclose(cool["canon"].map(dense["grid_ul95_v37"]), cool["pdot_ul95_dpyr"], rtol=0, atol=1e-12)
    cool["pdot_ul95_dpyr"] = cool["canon"].map(dense["dense_ul95_exact"]).astype(float)
    inj = pd.read_csv(DELIV_DIR / "results" / "injection_calibration.csv")
    rob = pd.read_csv(DELIV_DIR / "results" / "robustness_summary.csv")
    ep = pd.read_csv(DELIV_DIR / "results" / "ep_floors_summary.csv")
    tess = pd.read_csv(DELIV_DIR / "results" / "tess_hot_census.csv")
    cat = pd.read_csv(DELIV_DIR / "prepared" / "master_catalog_enriched.csv")

    # Parse paper/macros.tex independently
    macros_tex = (PAPER_DIR / "macros.tex").read_text(encoding="utf-8")
    tex_macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", macros_tex))
    assert len(tex_macros) >= 87

    m2 = cool["oscillatory_vs_M4"].astype(bool).to_numpy()
    res = cool["resolved_Q"].astype(bool).to_numpy()
    m2inj = inj[inj["truth"] == "M2"]
    crit = max(5.0, float(np.percentile(m2inj["dlnz"], 99.0)))

    base = rob[rob["variant"] == "linear"].set_index("target")["dlnz_M1_M2"]
    flips = sum(
        1
        for _, r in rob.iterrows()
        if r["variant"] != "linear" and np.sign(r["dlnz_M1_M2"]) != np.sign(base.get(r["target"], np.nan))
    )

    ep_c = ep.copy()
    ep_c["canon"] = ep_c["target"].map(P37.canon_name)
    non_m4 = (cool["sed_class"] == "shell") & (cool["canon"] != "IRAS20000+3239")
    ep_mid = ep_c.loc[ep_c["canon"].isin(cool.loc[non_m4, "canon"]), "ep_0.0136"]
    bd = tess[tess["target"].str.contains("2491")].iloc[0]

    recomputed = {
        "NCatalogTotal": str(len(cat)),
        "NKluskaDisc": str(int((cat["sed_class"] == "disc").sum())),
        "NCoolTargets": str(len(cool)),
        "NCoolShell": str(int((cool["sed_class"] == "shell").sum())),
        "NCoolRUWEExclude": str(int((cool["ruwe_tier"] == "Exclude_L").sum())),
        "NCoolRUWEClean": str(int((cool["ruwe_tier"] != "Exclude_L").sum())),
        "NCloseDoublets": str(int(((cool["p2_over_p1"] >= 0.86) & (cool["p2_over_p1"] <= 1.16)).sum())),
        "NResolvedQ": str(int(res.sum())),
        "NOscillatoryVsRedNoise": str(int(m2.sum())),
        "NOscillatoryResolved": str(int((m2 & res).sum())),
        "NRedNoiseTotal": str(int((~m2).sum())),
        "NRedNoiseBorder": str(int(((~m2) & (cool["dlnz_M2_M4"].abs() < 3)).sum())),
        "NRedNoiseStrong": str(int(((~m2) & (cool["dlnz_M2_M4"] <= -5)).sum())),
        "NSHOBeatsAM": str(int((cool["dlnz_M1AM_M2"] <= -5).sum())),
        "MinESS": str(int(round(cool["min_ess"].min()))),
        "MaxESS": str(int(round(cool["min_ess"].max()))),
        "NHitMaxcall": str(int(cool["any_hit_maxcall"].sum())),
        "SigmaMin": f"{cool['sigma_50'].min():.3f}",
        "SigmaMax": f"{cool['sigma_50'].max():.3f}",
        "OscSigmaMin": f"{cool.loc[m2, 'sigma_50'].min():.3f}",
        "OscSigmaMax": f"{cool.loc[m2, 'sigma_50'].max():.3f}",
        "OscQMin": f"{cool.loc[m2 & res, 'Q_50'].min():.2f}",
        "OscQMax": f"{cool.loc[m2 & res, 'Q_50'].max():.2f}",
        "OscDlnZMFMin": f"{cool.loc[m2, 'dlnz_M2_M4'].min():.1f}",
        "OscDlnZMFMax": f"{cool.loc[m2, 'dlnz_M2_M4'].max():.1f}",
        "OscDlnZOneTwoMin": f"{abs(cool.loc[m2, 'dlnz_M1_M2']).min():.1f}",
        "OscDlnZOneTwoMax": f"{abs(cool.loc[m2, 'dlnz_M1_M2']).max():.1f}",
        "OscDlnZAMMin": f"{abs(cool.loc[m2, 'dlnz_M1AM_M2']).min():.1f}",
        "OscDlnZAMMax": f"{abs(cool.loc[m2, 'dlnz_M1AM_M2']).max():.1f}",
        "BandScaleMin": f"{cool['s_rc_50'].min():.2f}",
        "BandScaleMax": f"{cool['s_rc_50'].max():.2f}",
        "BandScaleMed": f"{cool['s_rc_50'].median():.2f}",
        "NRobVariants": str(len(rob)),
        "NRobFlips": str(flips),
        "RobClipMedPct": f"{abs(np.median(rob.loc[rob['variant'] == 'clip3sig', 'delta_sigma_pct'])):.1f}",
        "RobSplineMedPct": f"{abs(np.median(rob.loc[rob['variant'] == 'spline500', 'delta_sigma_pct'])):.1f}",
        "RobVOnlyMedPct": f"{abs(np.median(rob.loc[rob['variant'] == 'v_only', 'delta_sigma_pct'])):.1f}",
        "RobSingleBandMedPct": f"{abs(np.median(rob.loc[rob['variant'] == 'single_band', 'delta_sigma_pct'])):.1f}",
        "NInjPairs": str(len(inj)),
        "NInjFits": str(2 * len(inj)),
        "NInjMOne": str(int((inj["truth"] == "M1").sum())),
        "NInjMAM": str(int((inj["truth"] == "M1_AM").sum())),
        "NInjMTwo": str(int((inj["truth"] == "M2").sum())),
        "NInjMThree": str(int((inj["truth"] == "M3").sum())),
        "CalibDeltaLnZCrit": f"{crit:.1f}",
        "CalibMTwoPNN": f"{np.percentile(m2inj['dlnz'], 99):.1f}",
        "CalibMOneMin": f"{inj.loc[inj['truth'] == 'M1', 'dlnz'].min():.1f}",
        "CalibMOneMed": f"{inj.loc[inj['truth'] == 'M1', 'dlnz'].median():.1f}",
        "CalibMOneMax": f"{inj.loc[inj['truth'] == 'M1', 'dlnz'].max():.1f}",
        "CalibMTwoMin": f"{m2inj['dlnz'].min():.1f}",
        "CalibMTwoMed": f"{m2inj['dlnz'].median():.1f}",
        "CalibMTwoMax": f"{m2inj['dlnz'].max():.1f}",
        "CalibMAMMin": f"{inj.loc[inj['truth'] == 'M1_AM', 'dlnz'].min():.1f}",
        "CalibMAMMed": f"{inj.loc[inj['truth'] == 'M1_AM', 'dlnz'].median():.1f}",
        "CalibMAMMax": f"{inj.loc[inj['truth'] == 'M1_AM', 'dlnz'].max():.1f}",
        "CalibMTPR": f"{100.0 * np.mean(inj.loc[inj['truth'] == 'M1', 'dlnz'] >= crit):.1f}",
        "CalibMFPR": f"{100.0 * np.mean(m2inj['dlnz'] >= crit):.1f}",
        "CalibQResMed": f"{m2inj['Q_res'].median():.2f}",
        "CalibQTwoResPct": f"{100.0 * np.mean(inj[inj['Q_true'] == 2]['Q_95'] <= inj[inj['Q_true'] == 2]['Q_res']):.1f}",
        "CalibQTwoMed": f"{inj.loc[inj['Q_true'] == 2, 'Q_50'].median():.2f}",
        "CalibQFiveResPct": f"{100.0 * np.mean(inj[inj['Q_true'] == 5]['Q_95'] <= inj[inj['Q_true'] == 5]['Q_res']):.1f}",
        "CalibQFiveMed": f"{inj.loc[inj['Q_true'] == 5, 'Q_50'].median():.2f}",
        "CalibMThreeMin": f"{inj.loc[inj['truth'] == 'M3', 'dlnz'].min():.1f}",
        "CalibMThreeMax": f"{inj.loc[inj['truth'] == 'M3', 'dlnz'].max():.1f}",
        "NHThreeDriftDetections": str(int(cool["h3_drift_pass"].sum())),
        "NDriftBelowTP": str(int((cool["pdot_ul95_dpyr"] < 0.6).sum())),
        "DriftULMin": f"{cool['pdot_ul95_dpyr'].min():.3f}",
        "DriftULSecond": f"{sorted(cool['pdot_ul95_dpyr'])[1]:.3f}",
        "EPFloorMidMin": f"{ep_mid.min():.3f}",
        "EPFloorMidMax": f"{ep_mid.max():.3f}",
        "NHotTESS": str(len(tess)),
        "NHotSectorsTot": str(int(tess["n_sectors"].sum())),
        "NHotDetections": str(int(tess["detections"].sum())),
        "NHotNulls": str(int((tess["detections"] == 0).sum())),
        "NHotSPOC": str(int(tess["crowdsap_status"].str.startswith("SPOC").sum())),
        "NHotQLP": str(int(tess["crowdsap_status"].str.startswith("QLP").sum())),
        "NHotSubTenMmag": str(int((tess["amp_ul_999_mmag"] < 10).sum())),
        "HotTeffMin": str(int(round(tess["teff"].min()))),
        "HotTeffMax": str(int(round(tess["teff"].max()))),
        "HotBaseMin": f"{tess['baseline_d'].min():.1f}",
        "HotBaseMax": f"{tess['baseline_d'].max():.1f}",
        "HotULMinMmag": f"{tess['amp_ul_999_mmag'].min():.2f}",
        "HotULMaxMmag": f"{tess['amp_ul_999_mmag'].max():.2f}",
        "HotMedianULMmag": f"{tess['amp_ul_999_mmag'].median():.2f}",
        "BDCandPeriod": f"{bd['peak_period_d']:.3f}",
        "BDCandAmpMmag": f"{bd['peak_amp_mmag']:.2f}",
        "BDCandULMmag": f"{bd['amp_ul_999_mmag']:.2f}",
    }

    assert len(recomputed) == 87
    assert set(recomputed.keys()) <= set(tex_macros.keys())
    assert recomputed["NDriftBelowTP"] == "5"
    for k, v in recomputed.items():
        assert tex_macros[k] == v, f"Macro mismatch for {k}: paper={tex_macros[k]} vs csv={v}"

    # Parse all cells of Tables 1-4 and check exact parity
    def _parse_tex_rows(path: Path):
        text = path.read_text(encoding="utf-8")
        body = text.split("\\startdata", 1)[1].split("\\enddata", 1)[0]
        parsed = []
        for line in body.splitlines():
            s = line.strip()
            if not s or s.startswith("\\hline"):
                continue
            if s.endswith("\\\\"):
                s = s[:-2].strip()
            parsed.append([c.strip() for c in s.split(" & ")])
        return parsed

    def _pretty(name: str) -> str:
        s = str(name).strip().replace("_", " ")
        s = re.sub(r"^IRAS([0-9Z])", r"IRAS \1", s, flags=re.I)
        s = re.sub(r"^AFGL([0-9])", r"AFGL \1", s, flags=re.I)
        s = re.sub(r"^BD\+(\d+)\s*(\d+)", r"BD+\1 \2", s)
        s = re.sub(r"^CD-(\d+)\s*(\d+)", r"CD-\1 \2", s)
        s = s.replace("SP2_g", "SP2\\_g").replace("SP2_V", "SP2\\_V")
        return s.replace("-", "$-$")

    def _num(x, n=1, sign=False):
        if pd.isna(x):
            return "\\nodata"
        out = f"{float(x):{'+' if sign else ''}.{n}f}"
        return "$-$" + out[1:] if out.startswith("-") else out

    def _nd(x):
        return "\\nodata" if pd.isna(x) else f"{int(round(float(x)))}"

    # Table 1
    t1_tex = _parse_tex_rows(PAPER_DIR / "tables" / "tab1_sample.tex")
    t1_exp = []
    for _, r in cool.sort_values("canon").iterrows():
        bands = ", ".join(str(b).replace("_", "\\_") for b in str(r["bands"]).split(","))
        t1_exp.append([
            _pretty(r["canon"]), bands, str(int(r["n_obs"])),
            _num(r["baseline_yr"], 2), _num(r["baseline_cycles"], 1),
            _num(r["p1"], 2), _num(r["p2_over_p1"], 3),
            _nd(r["teff"]), _nd(r["lum"]), _num(r["ruwe"], 2) if pd.notna(r["ruwe"]) else "\\nodata",
            str(r["sed_class"]), str(r["tier_h2_clean"]).replace("_", "\\_"),
        ])
    assert t1_tex == t1_exp

    # Table 2
    t2_tex = _parse_tex_rows(PAPER_DIR / "tables" / "tab2_ladder.tex")
    t2_exp = []
    for _, r in cool.iloc[np.argsort(-cool["dlnz_M2_M4"].to_numpy())].iterrows():
        is_m2 = bool(r["oscillatory_vs_M4"])
        q = _num(r["Q_50"], 2) + " [" + _num(r["Q_025"], 2) + ", " + _num(r["Q_95"], 2) + "]"
        if r["canon"] == "IRAS23304+6147":
            q = _num(r["Q_50"], 2) + " ($>6.1$)"
        cls = (
            "Oscillatory SHO$^{\\rm b}$" if is_m2 and r["resolved_Q"] and r["canon"] == "IRAS04296+3429"
            else "Oscillatory SHO" if is_m2 and r["resolved_Q"]
            else "Oscillatory SHO$^{\\rm a}$" if is_m2
            else "Aperiodic $M_4$" if r["dlnz_M2_M4"] <= -5
            else "Damped border"
        )
        t2_exp.append([
            _pretty(r["canon"]), _num(r["dlnz_M1_M2"], 1, True), _num(r["dlnz_M1AM_M2"], 1, True),
            _num(r["dlnz_M2_M4"], 1, True), q, _num(r["Q_res"], 2),
            _num(r["sigma_50"], 3) + " [" + _num(r["sigma_025"], 3) + ", " + _num(r["sigma_975"], 3) + "]",
            _num(r["s_rc_50"], 2), str(int(round(r["min_ess"]))), cls,
        ])
    assert t2_tex == t2_exp

    # Table 3
    t3_tex = _parse_tex_rows(PAPER_DIR / "tables" / "tab3_drift_ep.tex")
    ep_by = ep_c.set_index("canon")
    t3_exp = []
    for _, r in cool.sort_values("canon").iterrows():
        e = ep_by.loc[r["canon"]]
        t3_exp.append([
            _pretty(r["canon"]), _num(r["p1"], 1), _num(r["baseline_yr"], 2),
            _num(r["dlnz_M3_M2"], 1, True), _num(r["pdot_ul95_dpyr"], 3),
            _num(r["lk_slope_dpyr"], 2, True), _num(r["lk_snr"], 2),
            *[_num(e[f"ep_{k}"], 3) for k in ("0.0020", "0.0050", "0.0136", "0.0200")],
        ])
    assert t3_tex == t3_exp

    # Table 4
    t4_tex = _parse_tex_rows(PAPER_DIR / "tables" / "tab4_tess.tex")
    t4_exp = []
    for _, r in tess.sort_values("target").iterrows():
        status = "SPOC" if str(r["crowdsap_status"]).startswith("SPOC") else "QLP$^{\\dagger}$"
        flag = "Cand." if r["detections"] > 0 else "Null"
        t4_exp.append([
            _pretty(r["target"]), _nd(r["teff"]), str(int(r["n_sectors"])), str(int(r["n_cadences"])),
            _num(r["baseline_d"], 1), status,
            _num(r["peak_period_d"], 2), _num(r["peak_power"], 4), _num(r["thresh_999"], 4),
            _num(r["amp_ul_999_mmag"], 2), str(int(r["n_sectors_confirm"])), flag,
        ])
    assert t4_tex == t4_exp


def test_appendix_tables_and_stress_macros_parity():
    """Tables A1-A3 and the stress-audit macros match results/validation_v37_stress/ exactly."""
    from scipy.stats import beta

    def rows_of(name):
        text = (PAPER_DIR / "tables" / f"{name}.tex").read_text(encoding="utf-8")
        body = text.split("\\startdata", 1)[1].split("\\enddata", 1)[0]
        out = []
        for line in body.splitlines():
            s = line.rstrip()
            if not s.strip() or s.strip().startswith("\\hline"):
                continue
            assert s.endswith("\\\\")
            out.append([c.strip() for c in s[:-2].split(" & ")])
        return out

    def sgn(x, n):
        out = f"{float(x):+.{n}f}"
        return "$-$" + out[1:] if out.startswith("-") else out

    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}",
                             (PAPER_DIR / "macros.tex").read_text(encoding="utf-8")))

    # Table A1 (period windows): 3 stars x 5 configurations
    win = pd.read_csv(STRESS_DIR / "period_window_audit.csv")
    order = ["IRAS04296+3429", "IRAS22272+5435", "IRAS05341+0852"]
    cfgs = ["base_pm3", "wide_pm15", "offset_p5", "offset_m5", "unguided_wide"]
    a1 = rows_of("tabA1_period_window")
    assert len(a1) == 15
    k = 0
    for canon in order:
        sub = win[win["canon"] == canon].set_index("config")
        for cfg in cfgs:
            r, row = sub.loc[cfg], a1[k]
            k += 1
            m1 = "\\nodata" if pd.isna(r["dlnz_M1_M2"]) else sgn(r["dlnz_M1_M2"], 2)
            assert row[2] == m1
            assert row[3] == sgn(r["dlnz_M2_M4_norm15_250"], 2)
            assert row[4] == sgn(r["shift_lnz_M2_norm15_250_vs_base"], 2)
            assert row[5] == f"{r['P1_50']:.2f} [{r['P1_025']:.2f}, {r['P1_975']:.2f}]"
            assert row[6] == f"{r['frac_P1_in_base_pm3']:.4f}"
            assert row[7] == f"{r['Q_50']:.2f} [{r['Q_025']:.2f}, {r['Q_95']:.2f}]"
            assert row[8] == str(int(round(r["min_ess"])))

    # Table A2 (expanded calibration): pooled rows with exact Clopper-Pearson intervals
    cs = pd.read_csv(STRESS_DIR / "expanded_calibration_summary.csv")
    cs = cs[cs["window"] == "POOLED"].set_index("subregime")
    a2 = rows_of("tabA2_stress_grid")
    assert len(a2) == len(cs) == 13
    seen = set()
    for row in a2:
        k_str, ci = row[1], row[2]
        kk, nn = (int(v) for v in k_str.split("/"))
        lo = 0.0 if kk == 0 else beta.ppf(0.025, kk, nn - kk + 1)
        hi = 1.0 if kk == nn else beta.ppf(0.975, kk + 1, nn - kk)
        assert ci == f"[{100 * lo:.1f}, {100 * hi:.1f}]"
        match = [s for s, r in cs.iterrows()
                 if int(r["k"]) == kk and int(r["n"]) == nn and str(int(round(r["min_ess"]))) == row[7]
                 and f"{r['Q50_med']:.2f}" == row[5] and s not in seen]
        assert len(match) == 1, row
        seen.add(match[0])
        r = cs.loc[match[0]]
        assert abs(float(r["ci95_lo"]) - lo) < 1e-9 and abs(float(r["ci95_hi"]) - hi) < 1e-9
        assert row[8] == str(int(r["n_hit_maxcall"]))
    assert seen == set(cs.index)

    # Table A3 (alternative comparators)
    alt = pd.read_csv(STRESS_DIR / "alt_models_osc6.csv")
    a3 = rows_of("tabA3_alt_models")
    assert len(a3) == len(alt) == 6
    for row, (_, r) in zip(a3, alt.iterrows()):
        assert row[1] == str(int(r["n_obs"]))
        assert row[4:9] == [sgn(r[c], 2) for c in (
            "dlnz_M1_M2_locked", "dlnz_M1_3mode_M2", "dlnz_M2_M4_locked", "dlnz_M2_M4_OU", "dlnz_M2_M4_Mat52")]

    # Key stress and calibration macros, recomputed independently
    inj = pd.read_csv(DELIV_DIR / "results" / "injection_calibration.csv")
    n_fp = int((inj["truth"] == "M2").sum())
    n_tp = int((inj["truth"] == "M1").sum())
    assert macros["CalibFPRHi"] == f"{100 * beta.ppf(0.975, 1, n_fp):.1f}" == "1.2"
    assert macros["CalibFPRHiOneSided"] == f"{100 * (1 - 0.05 ** (1 / n_fp)):.1f}" == "1.0"
    assert macros["CalibTPRLo"] == f"{100 * 0.025 ** (1 / n_tp):.1f}" == "95.2"
    assert macros["CalibTPRLoOneSided"] == f"{100 * 0.05 ** (1 / n_tp):.1f}" == "96.1"
    assert macros["CalibMThreeLo"] == "96.6"
    alt_mat = alt.set_index("canon")["dlnz_M2_M4_Mat52"]
    assert macros["AltMatRobustN"] == str(int((alt_mat >= 5).sum())) == "4"
    assert macros["AltMatIrasTTST"] == f"{alt_mat['IRAS22272+5435']:.2f}"
    assert macros["AltMatAfgl"] == f"{alt_mat['AFGL2688']:.2f}"
    corr = pd.read_csv(STRESS_DIR / "correlations_v37.csv").set_index(["subset", "y_var", "x_var"])
    assert macros["KenSigAllTau"] == f"{corr.loc[('all_12_cool', 'sigma_50', 'P_1'), 'kendall_tau']:+.3f}"
    assert macros["KenSigOscP"] == f"{corr.loc[('oscillatory_6', 'sigma_50', 'P_1'), 'kendall_p']:.3f}"
    dense = pd.read_csv(STRESS_DIR / "profile_pdot_constant_check.csv").set_index("canon")["dense_ul95_exact"]
    assert macros["PdotULIrasTwoThreeThreeZeroFour"] == f"{dense['IRAS23304+6147']:.3f}" == "0.660"
    assert macros["PdotULIrasZeroSevenOneThreeFour"] == f"{dense['IRAS07134+1005']:.3f}" == "1.748"
    assert macros["NDriftBelowTP"] == str(int((dense < 0.6).sum())) == "5"
    assert macros["MinESS"] == "1225"
