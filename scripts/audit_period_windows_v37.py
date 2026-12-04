#!/usr/bin/env python3
"""Audit 2: Period-window, seed-offset, and analytical Occam correction validation.

Tests whether restricting periods to +/-3% around GLS seeds introduces
look-elsewhere bias or misses posterior mass/aliases on 3 representative cool stars:
  - IRAS 04296+3429 (16.96 yr, highest resolved Q = 6.35)
  - IRAS 22272+5435 (10.08 yr, large-amplitude oscillatory shell, Q = 1.81)
  - IRAS 05341+0852 (sparsest damped-border star, N = 88, smallest |dlnZ(M1-M2)|)

Supports sharded cloud execution (--shard-idx, --num-shards) and --assemble.
Writes strictly to results/validation_v37_stress/period_window_audit.csv.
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
from celerite2 import terms
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parents[1]
DELIV_DIR = (
    ROOT / "results" / "cloud_deliverables_v37"
    if (ROOT / "results" / "cloud_deliverables_v37").exists()
    else ROOT / "results" / "v37"
)
OUT_DIR = ROOT / "results" / "validation_v37_stress"
CKPT_DIR = OUT_DIR / "ckpt_audit2"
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

TARGETS = ["IRAS04296+3429", "IRAS22272+5435", "IRAS05341+0852"]
CONFIGS_BALANCED = ["unguided_wide", "wide_pm15", "offset_p5", "offset_m5", "base_pm3"]
CONFIGS_ORDER = ["base_pm3", "wide_pm15", "offset_p5", "offset_m5", "unguided_wide"]


def fit_m1_windowed(lc, p1_lo, p1_hi, p2_lo, p2_hi, apply_occam, nlive, dlogz, maxcall, rstate):
    """Exact replica of P37 M1 fit with configurable period bounds and Occam toggle."""
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    dt = t - 0.5 * (t.min() + t.max())
    pmin, pmax = P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"]
    n_nl = 2
    ndim = n_nl + (2 * nb - 1)
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    offset_stds = np.full(nb, P37.CONFIG["offset_prior_std"])
    s0 = P37.CONFIG["linear_prior_std"]

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(math.log(p1_lo) + u[0] * math.log(p1_hi / p1_lo))
        x[1] = math.exp(math.log(p2_lo) + u[1] * math.log(p2_hi / p2_lo))
        jits, s_b = P37._unpack_band_params(u[n_nl:], nb)
        x[n_nl:n_nl + nb] = jits
        if nb > 1:
            x[n_nl + nb:] = s_b[1:]
        return x

    def loglike(x):
        w1 = 2.0 * np.pi / x[0]
        w2 = 2.0 * np.pi / x[1]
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
        ])
        b_stds = np.full(4, s0)
        return P37.woodbury_marginal_loglike(
            y, var_vec, np.hstack([offset_cols, basis]), np.concatenate([offset_stds, b_stds])
        )

    sampler = dynesty.NestedSampler(
        loglike, prior_transform, ndim, nlive=nlive, sample="rslice", bound="multi", rstate=rstate
    )
    sampler.run_nested(dlogz=dlogz, maxcall=maxcall, print_progress=False)
    res = sampler.results
    eq, ess = P37._weighted_samples(res)
    lnz_raw = float(np.asarray(res.logz).flatten()[-1])
    ncall_tot = int(np.sum(res.ncall))
    occam = (
        P37.occam_log_volume(p1_lo, p1_hi, pmin, pmax) + P37.occam_log_volume(p2_lo, p2_hi, pmin, pmax)
        if apply_occam
        else 0.0
    )
    return {
        "lnz": lnz_raw + occam,
        "lnz_raw": lnz_raw,
        "occam": occam,
        "ess": ess,
        "ncall": ncall_tot,
        "hit_maxcall": bool(ncall_tot >= maxcall),
        "p1_samples": eq[:, 0],
        "p2_samples": eq[:, 1],
    }


def fit_gp_windowed(lc, model_name, p1_lo, p1_hi, apply_occam, nlive, dlogz, maxcall, rstate):
    """Exact replica of P37 M2/M4 fit with configurable P1 bounds, Occam toggle, and P1 posterior summary."""
    t, y, err, b_idx, nb = lc["t"], lc["y"], lc["err"], lc["b_idx"], lc["n_bands"]
    pmin, pmax = P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"]
    lo_sig, hi_sig = math.log(P37.CONFIG["sigma_bounds"][0]), math.log(P37.CONFIG["sigma_bounds"][1])
    tn_k = truncnorm(0.0, P37.CONFIG["kappa_max"] / P37.CONFIG["kappa_sigma"], loc=0.0, scale=P37.CONFIG["kappa_sigma"])

    n_core = 3 if model_name == "M2" else 2
    ndim = n_core + (2 * nb - 1)
    lo_rho4, hi_rho4 = math.log(1.0), math.log(max(lc["baseline"], 100.0))
    offset_cols = np.column_stack([(b_idx == b).astype(float) for b in range(nb)])
    sigma_mu = P37.CONFIG["offset_prior_std"]

    def prior_transform(u):
        x = np.empty_like(u)
        x[0] = math.exp(lo_sig + u[0] * (hi_sig - lo_sig))
        if model_name == "M2":
            x[1] = math.exp(math.log(p1_lo) + u[1] * math.log(p1_hi / p1_lo))
            x[2] = float(tn_k.ppf(np.clip(u[2], 1e-9, 1.0 - 1e-9)))
        else:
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
            kernel = (
                terms.SHOTerm(sigma=sig, rho=rho, Q=1.0 / max(x[2], 1e-6))
                if model_name == "M2"
                else terms.Matern32Term(sigma=sig, rho=rho)
            )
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
    lnz_raw = float(np.asarray(res.logz).flatten()[-1])
    ncall_tot = int(np.sum(res.ncall))
    occam = P37.occam_log_volume(p1_lo, p1_hi, pmin, pmax) if (model_name == "M2" and apply_occam) else 0.0
    s025, s50, s975 = np.percentile(eq[:, 0], [2.5, 50.0, 97.5])
    out = {
        "lnz": lnz_raw + occam,
        "lnz_raw": lnz_raw,
        "occam": occam,
        "ess": ess,
        "ncall": ncall_tot,
        "hit_maxcall": bool(ncall_tot >= maxcall),
        "sigma_025": float(s025),
        "sigma_50": float(s50),
        "sigma_975": float(s975),
    }
    if model_name == "M2":
        p025, p50, p975 = np.percentile(eq[:, 1], [2.5, 50.0, 97.5])
        q_s = 1.0 / np.clip(eq[:, 2], 1e-6, None)
        q025, q50, q95, q975 = np.percentile(q_s, [2.5, 50.0, 95.0, 97.5])
        out.update({
            "P1_025": float(p025),
            "P1_50": float(p50),
            "P1_975": float(p975),
            "Q_025": float(q025),
            "Q_50": float(q50),
            "Q_95": float(q95),
            "Q_975": float(q975),
            "p1_samples": eq[:, 1],
        })
    return out


def _run_one_task(task):
    canon, target_disp, detrend_mode, cfg_name, seed_int = task
    ckpt_file = CKPT_DIR / f"{canon}__{cfg_name}.json"
    if ckpt_file.exists():
        print(f"  [RESUME] {target_disp} | {cfg_name}", flush=True)
        return json.loads(ckpt_file.read_text(encoding="utf-8"))

    t0 = time.time()
    raw_df = pd.read_parquet(DELIV_DIR / "prepared" / "cool_lcs" / f"{canon}.parquet")
    lc = P37.clean_and_detrend(raw_df, mode=detrend_mode)
    seeds = P37.gls_prewhiten_seeds(lc, P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"])
    p1_s, p2_s = seeds["p1"], seeds["p2"]
    pmin, pmax = P37.CONFIG["p_min_cool"], P37.CONFIG["p_max_cool"]
    base_p1_lo, base_p1_hi = max(pmin, p1_s * 0.97), min(pmax, p1_s * 1.03)
    base_p2_lo, base_p2_hi = max(pmin, p2_s * 0.97), min(pmax, p2_s * 1.03)

    run_m1 = True
    apply_occam = True
    nlive = P37.CONFIG["nlive_real"]
    dlogz = P37.CONFIG["dlogz_real"]
    maxcall = P37.CONFIG["maxcall_real"]

    if cfg_name == "base_pm3":
        p1_lo, p1_hi = base_p1_lo, base_p1_hi
        p2_lo, p2_hi = base_p2_lo, base_p2_hi
    elif cfg_name == "wide_pm15":
        p1_lo, p1_hi = max(pmin, p1_s * 0.85), min(pmax, p1_s * 1.15)
        p2_lo, p2_hi = max(pmin, p2_s * 0.85), min(pmax, p2_s * 1.15)
    elif cfg_name == "offset_p5":
        c1 = p1_s * 1.05
        p1_lo, p1_hi = max(pmin, c1 * 0.90), min(pmax, c1 * 1.10)
        p2_lo, p2_hi = base_p2_lo, base_p2_hi
    elif cfg_name == "offset_m5":
        c1 = p1_s * 0.95
        p1_lo, p1_hi = max(pmin, c1 * 0.90), min(pmax, c1 * 1.10)
        p2_lo, p2_hi = base_p2_lo, base_p2_hi
    elif cfg_name == "unguided_wide":
        p1_lo, p1_hi = 25.0, 200.0
        p2_lo, p2_hi = 25.0, 200.0
        apply_occam = False
        nlive = 350
        run_m1 = canon in ("IRAS05341+0852", "IRAS04296+3429")
    else:
        raise ValueError(cfg_name)

    rng = np.random.default_rng(seed_int)
    m2 = fit_gp_windowed(lc, "M2", p1_lo, p1_hi, apply_occam, nlive, dlogz, maxcall, rng)
    m4 = fit_gp_windowed(lc, "M4", p1_lo, p1_hi, False, nlive, dlogz, maxcall, rng)
    m1 = fit_m1_windowed(lc, p1_lo, p1_hi, p2_lo, p2_hi, apply_occam, nlive, dlogz, maxcall, rng) if run_m1 else None

    p1_samps = m2["p1_samples"]
    frac_in_base = float(np.mean((p1_samps >= base_p1_lo) & (p1_samps <= base_p1_hi)))
    frac_far = float(np.mean(np.abs(p1_samps - p1_s) / p1_s > 0.10))
    far_samps = p1_samps[np.abs(p1_samps - p1_s) / p1_s > 0.10]
    far_med = float(np.median(far_samps)) if len(far_samps) >= 5 else np.nan

    row = {
        "canon": canon,
        "target": target_disp,
        "config": cfg_name,
        "nlive": nlive,
        "dlogz": dlogz,
        "apply_occam": apply_occam,
        "p1_seed": float(p1_s),
        "p2_seed": float(p2_s),
        "p1_lo": float(p1_lo),
        "p1_hi": float(p1_hi),
        "p2_lo": float(p2_lo) if run_m1 else np.nan,
        "p2_hi": float(p2_hi) if run_m1 else np.nan,
        "occam_M1": float(m1["occam"]) if m1 is not None else np.nan,
        "occam_M2": float(m2["occam"]),
        "lnz_M1_raw": float(m1["lnz_raw"]) if m1 is not None else np.nan,
        "lnz_M1": float(m1["lnz"]) if m1 is not None else np.nan,
        "lnz_M2_raw": float(m2["lnz_raw"]),
        "lnz_M2": float(m2["lnz"]),
        "lnz_M4": float(m4["lnz"]),
        "dlnz_M1_M2": float(m1["lnz"] - m2["lnz"]) if m1 is not None else np.nan,
        "dlnz_M2_M4": float(m2["lnz"] - m4["lnz"]),
        "P1_50": m2["P1_50"],
        "P1_025": m2["P1_025"],
        "P1_975": m2["P1_975"],
        "frac_P1_in_base_pm3": frac_in_base,
        "frac_P1_far_10pct": frac_far,
        "P1_far_mode_med": far_med,
        "Q_50": m2["Q_50"],
        "Q_025": m2["Q_025"],
        "Q_95": m2["Q_95"],
        "sigma_50": m2["sigma_50"],
        "sigma_025": m2["sigma_025"],
        "sigma_975": m2["sigma_975"],
        "ess_M1": float(m1["ess"]) if m1 is not None else np.nan,
        "ess_M2": float(m2["ess"]),
        "ess_M4": float(m4["ess"]),
        "min_ess": float(min([m2["ess"], m4["ess"]] + ([m1["ess"]] if m1 is not None else []))),
        "ncall_M1": int(m1["ncall"]) if m1 is not None else 0,
        "ncall_M2": int(m2["ncall"]),
        "ncall_M4": int(m4["ncall"]),
        "hit_maxcall": bool(m2["hit_maxcall"] or m4["hit_maxcall"] or (m1 is not None and m1["hit_maxcall"])),
        "runtime_s": float(time.time() - t0),
    }
    ckpt_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(
        f"  [DONE] {target_disp} | {cfg_name}: M2-M4={row['dlnz_M2_M4']:.2f}, "
        f"M1-M2={row['dlnz_M1_M2']:.2f}, P1={row['P1_50']:.3f}, Q50={row['Q_50']:.2f}, "
        f"minESS={row['min_ess']:.0f}, hit_max={row['hit_maxcall']} ({row['runtime_s']:.1f}s)",
        flush=True,
    )
    return row


def assemble_outputs(rows):
    df = pd.DataFrame(rows)
    cfg_order = {c: i for i, c in enumerate(CONFIGS_ORDER)}
    df["_ord"] = df["config"].map(cfg_order)
    df = df.sort_values(["canon", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)

    base_map = df[df["config"] == "base_pm3"].set_index("canon")
    vol_25_200_vs_15_250 = math.log(math.log(200.0 / 25.0) / math.log(250.0 / 15.0))

    shifts_m1_m2, shifts_m2_m4, shifts_q, shifts_sig, shifts_p1, shifts_lnz_m2, dlnz_m2_m4_norm = [], [], [], [], [], [], []
    for _, r in df.iterrows():
        b = base_map.loc[r["canon"]]
        shifts_m1_m2.append(float(r["dlnz_M1_M2"] - b["dlnz_M1_M2"]) if pd.notna(r["dlnz_M1_M2"]) else np.nan)
        shifts_m2_m4.append(float(r["dlnz_M2_M4"] - b["dlnz_M2_M4"]))
        shifts_q.append(100.0 * (float(r["Q_50"]) - float(b["Q_50"])) / float(b["Q_50"]))
        shifts_sig.append(100.0 * (float(r["sigma_50"]) - float(b["sigma_50"])) / float(b["sigma_50"]))
        shifts_p1.append(100.0 * (float(r["P1_50"]) - float(b["P1_50"])) / float(b["P1_50"]))
        adj = vol_25_200_vs_15_250 if r["config"] == "unguided_wide" else 0.0
        shifts_lnz_m2.append(float((r["lnz_M2"] + adj) - b["lnz_M2"]))
        dlnz_m2_m4_norm.append(float(r["dlnz_M2_M4"] + adj))

    df["shift_dlnz_M1_M2_vs_base"] = shifts_m1_m2
    df["shift_dlnz_M2_M4_vs_base"] = shifts_m2_m4
    df["shift_lnz_M2_norm15_250_vs_base"] = shifts_lnz_m2
    df["dlnz_M2_M4_norm15_250"] = dlnz_m2_m4_norm
    df["shift_Q50_pct_vs_base"] = shifts_q
    df["shift_sigma50_pct_vs_base"] = shifts_sig
    df["shift_P1_50_pct_vs_base"] = shifts_p1

    out_path = OUT_DIR / "period_window_audit.csv"
    df.to_csv(out_path, index=False)
    print(f"[AUDIT 2 ASSEMBLED] {len(df)} rows -> {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()

    if args.assemble:
        ckpts = sorted(CKPT_DIR.glob("*.json"))
        if len(ckpts) != 15:
            raise RuntimeError(f"Expected 15 checkpoints in {CKPT_DIR}, found {len(ckpts)}")
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in ckpts]
        assemble_outputs(rows)
        return

    t_all = time.time()
    cool_df = pd.read_csv(DELIV_DIR / "results" / "cool_sample_results.csv").set_index("canon")

    # Interleave configs x targets for balanced sharding across runners
    all_tasks = []
    for c_idx, cfg in enumerate(CONFIGS_BALANCED):
        for t_idx, canon in enumerate(TARGETS):
            r = cool_df.loc[canon]
            seed_int = P37.CONFIG["seed"] + 2000 + t_idx * 100 + c_idx * 17
            all_tasks.append((canon, str(r["target"]), str(r["detrend_used"]), cfg, seed_int))

    shard_tasks = [tsk for i, tsk in enumerate(all_tasks) if (i % args.num_shards) == args.shard_idx]
    n_workers = args.workers if args.workers > 0 else min(6, max(1, len(shard_tasks)), os.cpu_count() or 4)
    print(f"[AUDIT 2] Shard {args.shard_idx}/{args.num_shards}: {len(shard_tasks)} tasks across {n_workers} workers...", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_one_task, tsk) for tsk in shard_tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    if args.num_shards == 1:
        assemble_outputs(rows)
    print(f"[AUDIT 2 SHARD {args.shard_idx} DONE] Elapsed {(time.time()-t_all)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
