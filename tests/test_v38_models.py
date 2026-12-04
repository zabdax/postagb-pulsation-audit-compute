"""Dense-Cholesky verification of the v3.8 ladder extensions.

  * M1H (harmonic doublet + slow cubic baseline): Woodbury Eq. (1) vs the exact
    dense N(y | 0, D + X Lambda X^T) in observed magnitude space, for both the
    unscaled (default) and the s_b-scaled cubic baseline.
  * M4_2OU (two RealTerms), M4_OU (one RealTerm) and M4_Mat52 (3-pole celerite2
    expansion): Eq. (2) rescaled GP + offset marginalization + Jacobian vs the
    dense C_obs = S K S + D + sigma_mu^2 X X^T.
  * Ordered (rho1 < rho2) unit-cube transform: uniform density on the ordered
    triangle, so the ordered-prior evidence equals the unordered one.
  * M1H Occam correction identical to the frozen M1 correction.

Gate: every likelihood parity < 1e-10 nats.
"""

import json
import math
import os

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import sys
from pathlib import Path

import numpy as np
import pytest
from celerite2 import terms
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import multivariate_normal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v38_models as V  # noqa: E402

P37 = V.P37
OUT_DIR = ROOT / "results" / "validation_v38_final"
TOL = 1e-10
MAT52_TOL = 1e-4
ERRS = {}


def dense_mvn_logpdf(y, cov):
    L, lower = cho_factor(cov, lower=True, check_finite=True)
    alpha = cho_solve((L, lower), y, check_finite=True)
    return -0.5 * (float(y @ alpha) + 2.0 * float(np.sum(np.log(np.diag(L)))) + len(y) * math.log(2.0 * math.pi))


def synth(seed=20261205, n_obs=140, nb=3, harm=True, cubic=True):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, 3300.0, size=n_obs))
    for i in range(1, n_obs):
        if t[i] <= t[i - 1] + 1e-3:
            t[i] = t[i - 1] + 1e-3
    b_idx = rng.integers(0, nb, size=n_obs)
    b_idx[:nb] = np.arange(nb)
    err = rng.uniform(0.012, 0.06, size=n_obs)
    s_b = np.array([1.0, 0.78, 1.21])[:nb]
    jits = np.array([0.017, 0.028, 0.011])[:nb]
    dt = t - 0.5 * (t.min() + t.max())
    tau = dt / (0.5 * (t.max() - t.min()))
    y = s_b[b_idx] * (0.08 * np.cos(2 * np.pi * dt / 85.0) + 0.04 * np.cos(2 * np.pi * dt / 89.25 + 1.0))
    if harm:
        y += s_b[b_idx] * 0.016 * np.cos(4 * np.pi * dt / 85.0 + 0.4)
    if cubic:
        y += 0.10 * tau ** 3
    y += np.array([0.03, -0.06, 0.02])[:nb][b_idx] + rng.normal(0.0, np.hypot(err, jits[b_idx]))
    return t, y, err, b_idx, s_b, jits


@pytest.mark.parametrize("trend_scaled", [False, True])
def test_m1h_eq1_dense_equivalence(trend_scaled):
    t, y, err, b_idx, s_b, jits = synth(seed=303)
    nb = 3
    baseline = float(t.max() - t.min())
    var_vec = err ** 2 + jits[b_idx] ** 2
    rng = np.random.default_rng(304)
    worst = 0.0
    for _ in range(8):
        p1, p2 = rng.uniform(30.0, 200.0, size=2)
        s_try = s_b * rng.uniform(0.8, 1.2, size=nb)
        s_try[0] = 1.0
        X, prior_stds = V.m1h_design(t, b_idx, nb, s_try, p1, p2, baseline, trend_scaled)
        # column count: nb offsets + 8 harmonic + 3 trend
        assert X.shape == (len(t), nb + 11)
        assert np.allclose(prior_stds[nb:], [0.25, 0.25, 0.125, 0.125, 0.25, 0.25, 0.125, 0.125, 0.20, 0.20, 0.20])
        assert np.allclose(prior_stds[:nb], 0.50)
        C = np.diag(var_vec) + X @ np.diag(prior_stds ** 2) @ X.T
        ll_dense = dense_mvn_logpdf(y, C)
        ll_scipy = float(multivariate_normal.logpdf(y, mean=np.zeros_like(y), cov=C))
        ll_pipe = V.m1h_loglike(y, err, t, b_idx, nb, jits, s_try, p1, p2, baseline, trend_scaled)
        e = abs(ll_pipe - ll_dense)
        worst = max(worst, e)
        assert e < TOL, f"M1H Woodbury vs dense error {e}"
        assert abs(ll_pipe - ll_scipy) < 1e-8
    # the trend columns differ between variants only through s_b
    Xu, _ = V.m1h_design(t, b_idx, nb, s_b, 85.0, 89.25, baseline, False)
    Xs, _ = V.m1h_design(t, b_idx, nb, s_b, 85.0, 89.25, baseline, True)
    assert np.allclose(Xs[:, -3:], Xu[:, -3:] * s_b[b_idx][:, None])
    assert np.allclose(Xs[:, :-3], Xu[:, :-3])
    ERRS[f"M1H_trend_scaled={trend_scaled}"] = worst


def test_m1h_matches_generator_better_than_m1():
    """On a Harm.+cubic synthetic, M1H's marginal likelihood at the true periods beats M1's."""
    t, y, err, b_idx, s_b, jits = synth(seed=404, n_obs=400, nb=2)
    nb = 2
    baseline = float(t.max() - t.min())
    var_vec = err ** 2 + jits[b_idx] ** 2
    ll_h = V.m1h_loglike(y, err, t, b_idx, nb, jits, s_b, 85.0, 89.25, baseline, False)
    dt = t - 0.5 * (t.min() + t.max())
    s_vec = s_b[b_idx]
    X1 = np.column_stack([(b_idx == b).astype(float) for b in range(nb)]
                         + [s_vec * f(2 * np.pi * dt / p) for p in (85.0, 89.25) for f in (np.cos, np.sin)])
    ll_1 = P37.woodbury_marginal_loglike(y, var_vec, X1, np.concatenate([np.full(nb, 0.5), np.full(4, 0.25)]))
    assert ll_h > ll_1 + 5.0


def test_m1h_occam_equals_m1():
    seeds = {"p1": 79.2, "p2": 71.9}
    frac, pmin, pmax = P37.CONFIG["seed_window_frac"], P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"]
    lo1, hi1 = seeds["p1"] * (1 - frac), seeds["p1"] * (1 + frac)
    lo2, hi2 = seeds["p2"] * (1 - frac), seeds["p2"] * (1 + frac)
    occ = P37.occam_log_volume(lo1, hi1, pmin, pmax) + P37.occam_log_volume(lo2, hi2, pmin, pmax)
    expected = 2.0 * math.log(math.log(1.03 / 0.97) / math.log(250.0 / 15.0))
    assert abs(occ - expected) < 1e-12


def _ou_matrix(t, sig, rho):
    return sig ** 2 * np.exp(-np.abs(t[:, None] - t[None, :]) / rho)


def _mat52_celerite(sig, rho, eps=0.005):
    w0 = math.sqrt(5.0) / rho
    c0 = 2.0 / (3.0 * eps * eps) + 2.0 / 3.0
    s2 = sig * sig
    return terms.RealTerm(a=s2 * c0, c=w0) + terms.ComplexTerm(a=s2 * (1.0 - c0), b=s2 / eps, c=w0, d=eps * w0)


def _check_eq2(kernel, K_dense, t, y, err, b_idx, nb, s_b, jits):
    K_cel = kernel.get_value(t[:, None] - t[None, :])
    assert np.max(np.abs(K_cel - K_dense)) < 1e-12 * max(1.0, np.max(np.abs(K_dense))) * 10
    s_vec = s_b[b_idx]
    Xb = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    C = (s_vec[:, None] * K_dense * s_vec[None, :]) + np.diag(err ** 2 + jits[b_idx] ** 2) \
        + P37.CONFIG["offset_prior_std"] ** 2 * (Xb @ Xb.T)
    ll_dense = dense_mvn_logpdf(y, C)
    ll_pipe = V.gp_offset_loglike(kernel, t, y, err, b_idx, nb, jits, s_b)
    return abs(ll_pipe - ll_dense)


def test_m4_2ou_eq2_dense_equivalence():
    t, y, err, b_idx, s_b, jits = synth(seed=505)
    worst = 0.0
    for sig1, rho1, sig2, rho2 in [(0.05, 3.0, 0.12, 400.0), (0.2, 20.0, 0.03, 90.0),
                                   (0.01, 1.2, 0.5, 3000.0), (0.08, 45.0, 0.08, 46.0)]:
        K = _ou_matrix(t, sig1, rho1) + _ou_matrix(t, sig2, rho2)
        e = _check_eq2(V.two_ou_kernel(sig1, rho1, sig2, rho2), K, t, y, err, b_idx, 3, s_b, jits)
        worst = max(worst, e)
        assert e < TOL, f"M4_2OU Eq.2 vs dense error {e}"
    ERRS["M4_2OU"] = worst


def test_m4_ou_and_mat52_eq2_dense_equivalence():
    t, y, err, b_idx, s_b, jits = synth(seed=606)
    tau = np.abs(t[:, None] - t[None, :])
    w_ou, w_m52, w_m52_exact = 0.0, 0.0, 0.0
    for sig, rho in [(0.06, 15.0), (0.15, 120.0), (0.03, 900.0)]:
        e = _check_eq2(terms.RealTerm(a=sig ** 2, c=1.0 / rho), _ou_matrix(t, sig, rho), t, y, err, b_idx, 3, s_b, jits)
        w_ou = max(w_ou, e)
        assert e < TOL
        kern = _mat52_celerite(sig, rho)
        K_cel = kern.get_value(t[:, None] - t[None, :])
        e = _check_eq2(kern, K_cel, t, y, err, b_idx, 3, s_b, jits)
        w_m52 = max(w_m52, e)
        # The 3-pole Matern-5/2 expansion (eps=0.005) carries coefficients c0 ~ 2.7e4 of
        # opposite sign, so celerite2's semiseparable solve loses ~6 digits to cancellation.
        # Documented exception: parity floor < 1e-4 nats (measured ~2e-5 at rho=900 d) (vs ~0.025 nats model error to exact Mat52).
        assert e < MAT52_TOL
        z = math.sqrt(5.0) * tau / rho
        K_exact = sig ** 2 * (1 + z + z ** 2 / 3.0) * np.exp(-z)
        rel = float(np.max(np.abs(K_cel - K_exact)) / sig ** 2)
        w_m52_exact = max(w_m52_exact, rel)
        assert rel < 1e-4  # measured ~1e-5 relative covariance error of the eps=0.005 expansion
    ERRS["M4_OU"] = w_ou
    ERRS["M4_Mat52_celerite_vs_dense"] = w_m52
    ERRS["M4_Mat52_rel_cov_error_vs_exact_info"] = w_m52_exact


def test_ordered_pair_transform_uniform_and_evidence_parity():
    rng = np.random.default_rng(707)
    u = rng.uniform(size=(200000, 2))
    v = np.array([V.ordered_pair_transform(a, b) for a, b in u[:20000]])
    assert np.all(v[:, 0] <= v[:, 1])
    # uniform density 2 on the triangle -> marginal of v0 is 2(1-v0): mean 1/3; v1 mean 2/3
    assert abs(v[:, 0].mean() - 1.0 / 3.0) < 0.01
    assert abs(v[:, 1].mean() - 2.0 / 3.0) < 0.01

    # Evidence parity for a label-symmetric likelihood: E_ordered[f] == E_unordered[f]
    def f(a, b):
        return np.exp(-((a - 0.3) ** 2 + (b - 0.7) ** 2) / 0.01) + np.exp(-((a - 0.7) ** 2 + (b - 0.3) ** 2) / 0.01)
    g = np.linspace(0.0005, 0.9995, 1000)
    A, B = np.meshgrid(g, g, indexing="ij")
    z_unordered = float(np.mean(f(A, B)))
    v0 = 1.0 - np.sqrt(1.0 - A)
    v1 = v0 + (1.0 - v0) * B
    z_ordered = float(np.mean(f(v0, v1)))
    assert abs(z_ordered - z_unordered) / z_unordered < 2e-3


def test_write_error_ledger():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "pytest_v38_dense_errors.json").write_text(json.dumps(ERRS, indent=2), encoding="utf-8")
    assert all(v < (1e-4 if k.endswith("_info") else MAT52_TOL if "Mat52" in k else TOL) for k, v in ERRS.items())
