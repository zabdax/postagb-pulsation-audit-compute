#!/usr/bin/env python3
"""Audit 4: Alternative red-noise kernels and 3-mode deterministic comparator on the 6 oscillatory stars.

Targets:
  AFGL 2688, IRAS 04296+3429, IRAS 19500-1709, IRAS 22223+4327, IRAS 22272+5435, IRAS 23304+6147

Models fitted per target (same dynesty rslice settings: nlive=250, dlogz=0.15, maxcall=2.5M):
  1. M1_3mode:      3-mode stationary coherent model (GLS pre-whitened P1, P2, P3 +/- 3%,
                    same Woodbury marginalization, exact 3-period Occam correction vs [15, 250] d).
  2. M4_OU:         Aperiodic Ornstein-Uhlenbeck / Matern-1/2 kernel (celerite2 RealTerm)
                    with identical rescaled offset marginalization and -sum(ln s_b) Jacobian.
  3. M4_Mat52:      Aperiodic Matern-5/2 kernel via 3-pole O(N) celerite2 expansion (eps=0.005,
                    matching exact Matern-5/2 covariance to ~9e-8 and log-likelihood to ~0.025 nats)
                    with identical rescaled offset marginalization and -sum(ln s_b) Jacobian.
  4. M4_Mat52_dense (optional small-N cross-check): Exact dense Cholesky Matern-5/2 in original
                    magnitude space.

Supports sharded execution (--shard-idx, --num-shards) and --assemble.
Writes strictly to results/validation_v37_stress/alt_models_osc6.csv.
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
import dynesty
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
from celerite2 import terms
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
DELIV_DIR = (
    ROOT / "results" / "cloud_deliverables_v37"
    if (ROOT / "results" / "cloud_deliverables_v37").exists()
    else ROOT / "results" / "v37"
)
OUT_DIR = ROOT / "results" / "validation_v37_stress"
CKPT_DIR = OUT_DIR / "ckpt_audit4"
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

OSC6_CANONS = [
    "AFGL2688",
    "IRAS04296+3429",
    "IRAS19500-1709",
    "IRAS22223+4327",
    "IRAS22272+5435",
    "IRAS23304+6147",
]


def gls_prewhiten_3seeds(lc, p_min=15.0, p_max=250.0):
    t, y, err = lc["t"], lc["y"], lc["err"]
    freqs = np.linspace(1.0 / p_max, 1.0 / p_min, 20000)

    ls1 = LombScargle(t, y, err)
    f1 = float(freqs[np.argmax(ls1.power(freqs))])
    y_mod1 = ls1.model(t, f1)

    res1 = y - y_mod1
    ls2 = LombScargle(t, res1, err)
    f2 = float(freqs[np.argmax(ls2.power(freqs))])
    y_mod2 = ls2.model(t, f2)

    res2 = res1 - y_mod2
    ls3 = LombScargle(t, res2, err)
    f3 = float(freqs[np.argmax(ls3.power(freqs))])
    y_mod3 = ls3.model(t, f3)

    return {
        "p1": 1.0 / f1,
        "p2": 1.0 / f2,
        "p3": 1.0 / f3,
        "amp1": 0.5 * float(np.ptp(y_mod1)),
        "amp2": 0.5 * float(np.ptp(y_mod2)),
        "amp3": 0.5 * float(np.ptp(y_mod3)),
    }


def make_matern52_celerite_term(sigma: float, rho: float, eps: float = 0.005):
    """3-pole O(N) celerite2 approximation to Matern-5/2 with relative covariance error ~9e-8."""
    w0 = math.sqrt(5.0) / rho
    e2 = eps * eps
    c0 = 2.0 / (3.0 * e2) + 2.0 / 3.0
    c1 = 1.0 - c0
    s1 = 1.0 / eps
    s2 = sigma * sigma
    return terms.RealTerm(a=s2 * c0, c=w0) + terms.ComplexTerm(a=s2 * c1, b=s2 * s1, c=w0, d=eps * w0)


def fit_m1_3mode(lc, seeds3, nlive, dlogz, maxcall, rstate):
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    dt = t - 0.5 * (t.min() + t.max())
    frac, pmin, pmax = P37.CONFIG["seed_window_frac"], P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"]

    p1_lo, p1_hi = max(pmin, seeds3["p1"] * (1.0 - frac)), min(pmax, seeds3["p1"] * (1.0 + frac))
    p2_lo, p2_hi = max(pmin, seeds3["p2"] * (1.0 - frac)), min(pmax, seeds3["p2"] * (1.0 + frac))
    p3_lo, p3_hi = max(pmin, seeds3["p3"] * (1.0 - frac)), min(pmax, seeds3["p3"] * (1.0 + frac))

    n_nl = 3
    ndim = n_nl + (2 * nb - 1)
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    offset_stds = np.full(nb, P37.CONFIG["offset_prior_std"])
    s0 = P37.CONFIG["linear_prior_std"]
    b_stds = np.full(6, s0)
    prior_stds = np.concatenate([offset_stds, b_stds])

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(math.log(p1_lo) + u[0] * math.log(p1_hi / p1_lo))
        x[1] = math.exp(math.log(p2_lo) + u[1] * math.log(p2_hi / p2_lo))
        x[2] = math.exp(math.log(p3_lo) + u[2] * math.log(p3_hi / p3_lo))
        jits, s_b = P37._unpack_band_params(u[n_nl:], nb)
        x[n_nl:n_nl + nb] = jits
        if nb > 1:
            x[n_nl + nb:] = s_b[1:]
        return x

    def loglike(x):
        w1 = 2.0 * np.pi / x[0]
        w2 = 2.0 * np.pi / x[1]
        w3 = 2.0 * np.pi / x[2]
        jits = x[n_nl:n_nl + nb]
        s_b = np.ones(nb)
        if nb > 1:
            s_b[1:] = x[n_nl + nb:]
        s_vec = s_b[b_idx]
        var_vec = err ** 2 + jits[b_idx] ** 2
        basis = np.column_stack([
            s_vec * np.cos(w1 * dt),
            s_vec * np.sin(w1 * dt),
            s_vec * np.cos(w2 * dt),
            s_vec * np.sin(w2 * dt),
            s_vec * np.cos(w3 * dt),
            s_vec * np.sin(w3 * dt),
        ])
        return P37.woodbury_marginal_loglike(y, var_vec, np.hstack([offset_cols, basis]), prior_stds)

    sampler = dynesty.NestedSampler(
        loglike, prior_transform, ndim, nlive=nlive, sample="rslice", bound="multi", rstate=rstate
    )
    sampler.run_nested(dlogz=dlogz, maxcall=maxcall, print_progress=False)
    res = sampler.results
    _, ess = P37._weighted_samples(res)
    lnz_raw = float(np.asarray(res.logz).flatten()[-1])
    ncall_tot = int(np.sum(res.ncall))
    occam = (
        P37.occam_log_volume(p1_lo, p1_hi, pmin, pmax)
        + P37.occam_log_volume(p2_lo, p2_hi, pmin, pmax)
        + P37.occam_log_volume(p3_lo, p3_hi, pmin, pmax)
    )
    return {
        "lnz": lnz_raw + occam,
        "lnz_raw": lnz_raw,
        "occam": occam,
        "ess": ess,
        "ncall": ncall_tot,
        "hit_maxcall": bool(ncall_tot >= maxcall),
    }


def fit_m4_celerite_alt(lc, kind, nlive, dlogz, maxcall, rstate):
    """Alternative aperiodic GP (M4_OU via RealTerm or M4_Mat52 via 3-pole celerite2) with offset marginalization + Jacobian."""
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    lo_sig, hi_sig = math.log(P37.CONFIG["sigma_bounds"][0]), math.log(P37.CONFIG["sigma_bounds"][1])
    lo_rho4, hi_rho4 = math.log(1.0), math.log(max(lc["baseline"], 100.0))
    n_core = 2
    ndim = n_core + (2 * nb - 1)
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    sigma_mu = P37.CONFIG["offset_prior_std"]

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(lo_sig + u[0] * (hi_sig - lo_sig))
        x[1] = math.exp(lo_rho4 + u[1] * (hi_rho4 - lo_rho4))
        jits, s_b = P37._unpack_band_params(u[n_core:], nb)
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
            kernel = terms.RealTerm(a=sig ** 2, c=1.0 / rho) if kind == "M4_OU" else make_matern52_celerite_term(sig, rho, eps=0.005)
            gp = celerite2.GaussianProcess(kernel, mean=0.0)
            gp.compute(t, diag=var_tilde)
            val = P37.gp_marginal_offset_loglike(gp, y_tilde, X_tilde, sigma_mu, jac)
            return val if np.isfinite(val) else -1e30
        except Exception:
            return -1e30

    sampler = dynesty.NestedSampler(
        loglike, prior_transform, ndim, nlive=nlive, sample="rslice", bound="multi", rstate=rstate
    )
    sampler.run_nested(dlogz=dlogz, maxcall=maxcall, print_progress=False)
    res = sampler.results
    eq, ess = P37._weighted_samples(res)
    lnz = float(np.asarray(res.logz).flatten()[-1])
    ncall_tot = int(np.sum(res.ncall))
    return {
        "lnz": lnz,
        "ess": ess,
        "ncall": ncall_tot,
        "hit_maxcall": bool(ncall_tot >= maxcall),
        "sigma_50": float(np.median(eq[:, 0])),
        "rho_50": float(np.median(eq[:, 1])),
    }


def fit_m4_matern52_dense(lc, nlive, dlogz, maxcall, rstate):
    """Exact dense Cholesky Matern-5/2 kernel in original magnitude space (small-N parity verification)."""
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    n_obs = len(y)
    tau = np.abs(t[:, None] - t[None, :])
    lo_sig, hi_sig = math.log(P37.CONFIG["sigma_bounds"][0]), math.log(P37.CONFIG["sigma_bounds"][1])
    lo_rho4, hi_rho4 = math.log(1.0), math.log(max(lc["baseline"], 100.0))
    n_core = 2
    ndim = n_core + (2 * nb - 1)
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    offset_cov = (P37.CONFIG["offset_prior_std"] ** 2) * (offset_cols @ offset_cols.T)
    log2pi = math.log(2.0 * math.pi)
    sqrt5 = math.sqrt(5.0)

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(lo_sig + u[0] * (hi_sig - lo_sig))
        x[1] = math.exp(lo_rho4 + u[1] * (hi_rho4 - lo_rho4))
        jits, s_b = P37._unpack_band_params(u[n_core:], nb)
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
        var_vec = err ** 2 + jits[b_idx] ** 2
        z = (sqrt5 / rho) * tau
        K = (sig ** 2) * (1.0 + z + (z ** 2) / 3.0) * np.exp(-z)
        C = (s_vec[:, None] * K) * s_vec[None, :] + offset_cov
        C[np.diag_indices(n_obs)] += var_vec
        try:
            L, lower = cho_factor(C, lower=True, check_finite=False)
            alpha = cho_solve((L, lower), y, check_finite=False)
            quad = float(np.dot(y, alpha))
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            val = -0.5 * (quad + logdet + n_obs * log2pi)
            return val if np.isfinite(val) else -1e30
        except Exception:
            return -1e30

    sampler = dynesty.NestedSampler(
        loglike, prior_transform, ndim, nlive=nlive, sample="rslice", bound="multi", rstate=rstate
    )
    sampler.run_nested(dlogz=dlogz, maxcall=maxcall, print_progress=False)
    res = sampler.results
    eq, ess = P37._weighted_samples(res)
    lnz = float(np.asarray(res.logz).flatten()[-1])
    ncall_tot = int(np.sum(res.ncall))
    return {
        "lnz": lnz,
        "ess": ess,
        "ncall": ncall_tot,
        "hit_maxcall": bool(ncall_tot >= maxcall),
        "sigma_50": float(np.median(eq[:, 0])),
        "rho_50": float(np.median(eq[:, 1])),
    }


def _run_model_task(task):
    canon, cool_row, model_tag, seed_int = task
    ckpt_file = CKPT_DIR / f"{canon}__{model_tag}.json"
    if ckpt_file.exists():
        print(f"  [RESUME] {cool_row['target']} | {model_tag}", flush=True)
        return canon, model_tag, json.loads(ckpt_file.read_text(encoding="utf-8"))

    t0 = time.time()
    raw_df = pd.read_parquet(DELIV_DIR / "prepared" / "cool_lcs" / f"{canon}.parquet")
    lc = P37.clean_and_detrend(raw_df, mode=str(cool_row["detrend_used"]))
    seeds3 = gls_prewhiten_3seeds(lc, P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"])

    nlive = P37.CONFIG["nlive_real"]
    dlogz = P37.CONFIG["dlogz_real"]
    maxcall = P37.CONFIG["maxcall_real"]
    rng = np.random.default_rng(seed_int)

    if model_tag == "M1_3mode":
        res = fit_m1_3mode(lc, seeds3, nlive, dlogz, maxcall, rng)
    elif model_tag in ("M4_OU", "M4_Mat52"):
        res = fit_m4_celerite_alt(lc, model_tag, nlive, dlogz, maxcall, rng)
    elif model_tag == "M4_Mat52_dense":
        res = fit_m4_matern52_dense(lc, nlive, dlogz, maxcall, rng)
    else:
        raise ValueError(model_tag)

    res["elapsed_s"] = float(time.time() - t0)
    res["seeds3"] = seeds3
    ckpt_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"  [DONE] {cool_row['target']} | {model_tag}: lnz={res['lnz']:.2f}, "
        f"ess={res['ess']:.0f}, ncall={res['ncall']}, hit_max={res['hit_maxcall']} ({res['elapsed_s']:.1f}s)",
        flush=True,
    )
    return canon, model_tag, res


def assemble_outputs(cool_df):
    rows = []
    for canon in OSC6_CANONS:
        cr = cool_df.loc[canon]
        raw_df = pd.read_parquet(DELIV_DIR / "prepared" / "cool_lcs" / f"{canon}.parquet")
        lc = P37.clean_and_detrend(raw_df, mode=str(cr["detrend_used"]))
        seeds3 = gls_prewhiten_3seeds(lc, P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"])

        m_data = {}
        for mtag in ("M1_3mode", "M4_OU", "M4_Mat52", "M4_Mat52_dense"):
            ckpt_f = CKPT_DIR / f"{canon}__{mtag}.json"
            if ckpt_f.exists():
                m_data[mtag] = json.loads(ckpt_f.read_text(encoding="utf-8"))

        m1_3 = m_data.get("M1_3mode")
        m4_ou = m_data.get("M4_OU")
        m4_m52 = m_data.get("M4_Mat52")
        m4_m52_d = m_data.get("M4_Mat52_dense")

        lnz_m1 = float(cr["lnz_M1"])
        lnz_m2 = float(cr["lnz_M2"])
        lnz_m4 = float(cr["lnz_M4"])
        ess_list = [v["ess"] for v in m_data.values()]
        hit_any = any(bool(v.get("hit_maxcall", False)) for v in m_data.values())

        rows.append({
            "canon": canon,
            "target": str(cr["target"]),
            "n_obs": int(lc["n_obs"]),
            "n_bands": int(lc["n_bands"]),
            "p1_seed": float(seeds3["p1"]),
            "p2_seed": float(seeds3["p2"]),
            "p3_seed": float(seeds3["p3"]),
            "amp3_gls": float(seeds3["amp3"]),
            "lnz_M1_locked": lnz_m1,
            "lnz_M2_locked": lnz_m2,
            "lnz_M4_locked": lnz_m4,
            "lnz_M1_3mode": m1_3["lnz"] if m1_3 else np.nan,
            "lnz_M4_OU": m4_ou["lnz"] if m4_ou else np.nan,
            "lnz_M4_Mat52": m4_m52["lnz"] if m4_m52 else np.nan,
            "lnz_M4_Mat52_dense": m4_m52_d["lnz"] if m4_m52_d else np.nan,
            "dlnz_M1_M2_locked": lnz_m1 - lnz_m2,
            "dlnz_M1_3mode_M2": (m1_3["lnz"] - lnz_m2) if m1_3 else np.nan,
            "dlnz_M1_3mode_vs_M1": (m1_3["lnz"] - lnz_m1) if m1_3 else np.nan,
            "dlnz_M2_M4_locked": lnz_m2 - lnz_m4,
            "dlnz_M2_M4_OU": (lnz_m2 - m4_ou["lnz"]) if m4_ou else np.nan,
            "dlnz_M2_M4_Mat52": (lnz_m2 - m4_m52["lnz"]) if m4_m52 else np.nan,
            "dlnz_M2_M4_Mat52_dense": (lnz_m2 - m4_m52_d["lnz"]) if m4_m52_d else np.nan,
            "ess_M1_3mode": m1_3["ess"] if m1_3 else np.nan,
            "ess_M4_OU": m4_ou["ess"] if m4_ou else np.nan,
            "ess_M4_Mat52": m4_m52["ess"] if m4_m52 else np.nan,
            "ess_M4_Mat52_dense": m4_m52_d["ess"] if m4_m52_d else np.nan,
            "min_ess": float(min(ess_list)) if ess_list else np.nan,
            "ncall_M1_3mode": m1_3["ncall"] if m1_3 else 0,
            "ncall_M4_OU": m4_ou["ncall"] if m4_ou else 0,
            "ncall_M4_Mat52": m4_m52["ncall"] if m4_m52 else 0,
            "ncall_M4_Mat52_dense": m4_m52_d["ncall"] if m4_m52_d else 0,
            "hit_maxcall": hit_any,
        })

    df = pd.DataFrame(rows).sort_values("dlnz_M2_M4_locked", ascending=False).reset_index(drop=True)
    out_path = OUT_DIR / "alt_models_osc6.csv"
    df.to_csv(out_path, index=False)
    print(f"[AUDIT 4 ASSEMBLED] {len(df)} rows -> {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["M1_3mode", "M4_OU", "M4_Mat52"], choices=["M1_3mode", "M4_OU", "M4_Mat52", "M4_Mat52_dense"])
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()

    cool_df = pd.read_csv(DELIV_DIR / "results" / "cool_sample_results.csv").set_index("canon")
    if args.assemble:
        assemble_outputs(cool_df)
        return

    t_all = time.time()
    star_subset = [c for i, c in enumerate(OSC6_CANONS) if (i % args.num_shards) == args.shard_idx]
    tasks = []
    for canon in star_subset:
        idx = OSC6_CANONS.index(canon)
        row_d = cool_df.loc[canon].to_dict()
        for m_idx, mtag in enumerate(args.models):
            seed_int = P37.CONFIG["seed"] + 4000 + idx * 100 + m_idx * 13
            tasks.append((canon, row_d, mtag, seed_int))

    n_workers = args.workers if args.workers > 0 else min(6, max(1, len(tasks)), os.cpu_count() or 4)
    print(f"[AUDIT 4] Shard {args.shard_idx}/{args.num_shards}: {len(tasks)} fits ({args.models} on {star_subset}) across {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_model_task, tsk) for tsk in tasks]
        for fut in as_completed(futs):
            fut.result()

    if args.num_shards == 1:
        assemble_outputs(cool_df)
    print(f"[AUDIT 4 SHARD {args.shard_idx} DONE] Elapsed {(time.time()-t_all)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
