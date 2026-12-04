#!/usr/bin/env python3
"""v3.8 final compute: A2 (M1H x 12, M4_2OU x 6), A3 (unguided [15,250] d M2 x 12
with automatic M1H follow-up) and A4 (uncapped 4-cadence calibration).

Usage
  python scripts/run_v38_final.py --part real  --shard-idx K --num-shards N --workers 4
  python scripts/run_v38_final.py --part calib --shard-idx K --num-shards N --workers 4
  python scripts/run_v38_final.py --assemble

Checkpoints: results/validation_v38_final/ckpt_{real,calib}/<task>.json
Outputs:     m1h_all12.csv, m4_2ou_osc6.csv, unguided_all12.csv,
             expanded_calib_v38.csv, expanded_calib_v38_summary.csv
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v38_models as V  # noqa: E402

import celerite2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from celerite2 import terms  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402

P37, CFG = V.P37, V.CFG
OUT_DIR = V.OUT_DIR
CK_REAL = OUT_DIR / "ckpt_real"
CK_CAL = OUT_DIR / "ckpt_calib"
for _d in (CK_REAL, CK_CAL):
    _d.mkdir(parents=True, exist_ok=True)

COOL = pd.read_csv(V.DELIV_DIR / "results" / "cool_sample_results.csv").set_index("canon")
ALL12 = list(COOL.index)
OSC6 = ["AFGL2688", "IRAS04296+3429", "IRAS19500-1709", "IRAS22223+4327", "IRAS22272+5435", "IRAS23304+6147"]
MAXCALL_REAL = CFG["maxcall_real"]          # 2.5e6
MAXCALL_INJ = 1_000_000                     # uncapped v3.8 injection budget
NLIVE_UNGUIDED = 350
UNGUIDED = (15.0, 250.0)
FOLLOWUP_WIDE = (25.0, 200.0)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _save(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def locked_lc_and_seeds(canon):
    row = COOL.loc[canon]
    lc = V.load_locked_lc(canon, str(row["detrend_used"]))
    seeds = P37.gls_prewhiten_seeds(lc, CFG["p_min_cool"], CFG["p_max_cool"])
    assert abs(seeds["p1"] - row["p1"]) < 1e-6 * row["p1"], (canon, seeds["p1"], row["p1"])
    assert abs(seeds["p2"] - row["p2"]) < 1e-6 * row["p2"], (canon, seeds["p2"], row["p2"])
    return row, lc, seeds


# ---------------------------------------------------------------------------
# Real-star tasks
# ---------------------------------------------------------------------------
def real_tasks():
    tasks = []
    for i, c in enumerate(ALL12):
        n = int(COOL.loc[c, "n_obs"])
        nb = int(COOL.loc[c, "n_bands"])
        tasks.append((f"M1H__{c}", "M1H", c, CFG["seed"] + 8000 + i * 11, n * (1 + nb) * 1.0))
        tasks.append((f"UNG__{c}", "UNGUIDED", c, CFG["seed"] + 9000 + i * 11, n * (1 + nb) * 4.0))
    for i, c in enumerate(OSC6):
        n = int(COOL.loc[c, "n_obs"])
        nb = int(COOL.loc[c, "n_bands"])
        tasks.append((f"M4_2OU__{c}", "M4_2OU", c, CFG["seed"] + 8500 + i * 11, n * (1 + nb) * 1.5))
    return tasks


def run_real(task):
    tid, kind, canon, seed, _cost = task
    ck = CK_REAL / f"{tid}.json"
    if ck.exists():
        return json.loads(ck.read_text(encoding="utf-8"))
    t0 = time.time()
    row, lc, seeds = locked_lc_and_seeds(canon)
    rng = np.random.default_rng(seed)
    nlive, dlogz = CFG["nlive_real"], CFG["dlogz_real"]
    out = {"task": tid, "kind": kind, "canon": canon, "target": str(row["target"]),
           "n_obs": int(lc["n_obs"]), "n_bands": int(lc["n_bands"]), "baseline_d": float(lc["baseline"]),
           "p1_seed": float(seeds["p1"]), "p2_seed": float(seeds["p2"])}
    if kind == "M1H":
        r = V.fit_m1h_seeded(lc, seeds, nlive, dlogz, MAXCALL_REAL, rng)
        out.update({f"M1H_{k}": v for k, v in r.items()})
    elif kind == "M4_2OU":
        r = V.fit_m4_2ou(lc, nlive, dlogz, MAXCALL_REAL, rng)
        out.update({f"M4_2OU_{k}": v for k, v in r.items()})
    elif kind == "UNGUIDED":
        m2 = V.fit_gp_unguided(lc, "M2", UNGUIDED[0], UNGUIDED[1], NLIVE_UNGUIDED, dlogz, MAXCALL_REAL, rng)
        m4 = V.fit_gp_unguided(lc, "M4", UNGUIDED[0], UNGUIDED[1], NLIVE_UNGUIDED, dlogz, MAXCALL_REAL, rng)
        ps = m2.pop("p1_samples")
        lo3, hi3 = seeds["p1"] * 0.97, seeds["p1"] * 1.03
        q_res_u = lc["baseline"] / (CFG["q_res_factor"] * m2["P1_50"])
        res_u = bool(m2["Q_95"] <= q_res_u)
        osc_u = bool(m2["lnz"] - m4["lnz"] >= 5.0)
        shift = (m2["P1_50"] - seeds["p1"]) / seeds["p1"]
        trig = bool(abs(shift) > 0.05 or res_u != bool(row["resolved_Q"]) or osc_u != bool(row["oscillatory_vs_M4"]))
        out.update({f"M2u_{k}": v for k, v in m2.items()})
        out.update({f"M4u_{k}": v for k, v in m4.items()})
        out.update({"frac_in_pm3": float(np.mean((ps >= lo3) & (ps <= hi3))),
                    "P1_shift_frac": float(shift), "Q_res_unguided": float(q_res_u),
                    "resolved_Q_unguided": res_u, "osc_unguided": osc_u, "followup_triggered": trig})
        if trig:
            # M1H with both periods free in [25, 200] d (covers every unguided mode), Occam-normalized
            # to the [15, 250] d reference exactly as the seeded windows are.
            mh = V.fit_m1h(lc, FOLLOWUP_WIDE[0], FOLLOWUP_WIDE[1], FOLLOWUP_WIDE[0], FOLLOWUP_WIDE[1],
                           NLIVE_UNGUIDED, dlogz, MAXCALL_REAL, rng, apply_occam=True)
            out.update({f"M1Hw_{k}": v for k, v in mh.items()})
    out["elapsed_s"] = time.time() - t0
    _save(ck, out)
    print(f"  [DONE] {tid} ({out['elapsed_s']:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
WINDOWS = {
    "IRAS07134+1005": "IRAS 07134+1005",
    "IRAS04296+3429": "IRAS 04296+3429",
    "AFGL2688": "AFGL 2688",
    "IRAS22223+4327": "IRAS 22223+4327",
}


def window_lc(canon):
    raw = pd.read_parquet(V.DELIV_DIR / "prepared" / "cool_lcs" / f"{canon}.parquet")
    return P37._restrict_window_top2_bands(P37.clean_and_detrend(raw, mode="linear"))


def calib_specs():
    specs = []
    for w in ("IRAS04296+3429", "AFGL2688", "IRAS22223+4327"):
        specs += [(w, "null_ou"), (w, "null_sho035")]
    for w in WINDOWS:
        specs.append((w, "harm_cubic"))
    for w in ("AFGL2688", "IRAS22223+4327"):
        specs += [(w, "lowamp_coh"), (w, "lowamp_M2_Q2"), (w, "std_coh"), (w, "std_M2_Q2"), (w, "std_M2_Q5")]
    tasks = []
    for s_idx, (w, kind) in enumerate(specs):
        for b in range(3):
            tasks.append((f"{w}__{kind}__{b}", w, kind, 5, 5 * b, CFG["seed"] + 12000 + s_idx * 97 + b * 7))
    return tasks


def _fit(lc, seeds, models, rng):
    nl, dz = CFG["nlive_inj"], CFG["dlogz_inj"]
    out = {}
    for m in models:
        if m in ("M1",):
            out[m] = P37.fit_linear_or_chirp_model(lc, seeds, "M1", nl, dz, rng, maxcall=MAXCALL_INJ)
        elif m in ("M2", "M4"):
            out[m] = P37.fit_gp_model(lc, seeds, m, False, nl, dz, rng, maxcall=MAXCALL_INJ)
        elif m == "M1H":
            out[m] = V.fit_m1h_seeded(lc, seeds, nl, dz, MAXCALL_INJ, rng)
    return out


def _rec(w, kind, sub, variant, i, lc, truth, amp, q_true, ratio, res, p1_ref=85.0, extra=None):
    g = lambda m, k: float(res[m][k]) if m in res else np.nan  # noqa: E731
    row = {"window": WINDOWS[w], "kind": kind, "subregime": sub, "variant": variant, "rep_idx": i,
           "n_obs": int(lc["n_obs"]), "baseline_d": float(lc["baseline"]), "truth": truth, "amp": amp,
           "Q_true": q_true, "p2_over_p1": ratio,
           "lnz_M1": g("M1", "lnz"), "lnz_M1H": g("M1H", "lnz"), "lnz_M2": g("M2", "lnz"), "lnz_M4": g("M4", "lnz"),
           "Q_50": g("M2", "Q_50"), "Q_95": g("M2", "Q_95"),
           "Q_res": float(lc["baseline"] / (CFG["q_res_factor"] * p1_ref)),
           "min_ess": float(min(v["ess"] for v in res.values())),
           "max_ncall": int(max(v["ncall"] for v in res.values())),
           "hit_maxcall": bool(any(v["hit_maxcall"] for v in res.values()))}
    row["dlnz_M1_M2"] = row["lnz_M1"] - row["lnz_M2"]
    row["dlnz_M1H_M2"] = row["lnz_M1H"] - row["lnz_M2"]
    row["dlnz_M2_M4"] = row["lnz_M2"] - row["lnz_M4"]
    if extra:
        row.update(extra)
    return row


def _detrend_syn(lc_base, y, mode):
    df = pd.DataFrame({"t": lc_base["t"], "mag": y, "err": lc_base["err"],
                       "band": [lc_base["bands"][b] for b in lc_base["b_idx"]]})
    return P37.clean_and_detrend(df, mode=mode, mask_bright_sp2=False)


def run_calib(task):
    tid, w, kind, n_rep, off, seed = task
    ck = CK_CAL / f"{tid}.json"
    if ck.exists():
        return json.loads(ck.read_text(encoding="utf-8"))
    t0 = time.time()
    lc0 = window_lc(w)
    rng = np.random.default_rng(seed)
    t, err, b_idx, nb = lc0["t"], lc0["err"], lc0["b_idx"], lc0["n_bands"]
    s_true = np.ones(nb)
    s_true[1:] = 0.78
    s_vec = s_true[b_idx]
    dt = t - 0.5 * (t.min() + t.max())
    t_norm = dt / max(0.5 * lc0["baseline"], 1.0)
    noise = lambda: rng.normal(0.0, np.hypot(err, 0.015))  # noqa: E731
    diag = (err ** 2 + 0.015 ** 2) / (s_vec ** 2)
    p1, p2 = 85.0, 89.25
    rows = []
    for i in range(off, off + n_rep):
        if kind in ("null_ou", "null_sho035"):
            if kind == "null_ou":
                ts = float(math.exp(rng.uniform(math.log(20.0), math.log(150.0))))
                kern, sub, extra = terms.RealTerm(a=0.08 ** 2, c=1.0 / ts), "aperiodic_RealTerm_OU", {"tau_true_d": ts}
            else:
                ts = float(math.exp(rng.uniform(math.log(40.0), math.log(150.0))))
                kern, sub, extra = terms.SHOTerm(sigma=0.08, rho=ts, Q=0.35), "aperiodic_SHO_Q035", {"rho_true_d": ts}
            gp = celerite2.GaussianProcess(kern, mean=0.0)
            gp.compute(t, diag=diag)
            lc = _detrend_syn(lc0, s_vec * P37.draw_gp_sample(gp, len(t), rng), "linear")
            sd = P37.gls_prewhiten_seeds(lc, CFG["p_min_cool"], CFG["p_max_cool"])
            res = _fit(lc, sd, ("M2", "M4"), rng)
            extra["p1_gls"] = sd["p1"]
            rows.append(_rec(w, kind, sub, "linear", i, lc, kind, 0.08, np.nan, sd["ratio"], res, p1_ref=sd["p1"], extra=extra))
        elif kind == "harm_cubic":
            a1, a2, ah = 0.08, 0.04, 0.016
            seeds = {"p1": p1, "p2": p2, "amp1": a1, "amp2": a2, "ratio": p2 / p1}
            ph1, ph2, phh = rng.uniform(0.0, 2.0 * np.pi, 3)
            y = (s_vec * (a1 * np.cos(2 * np.pi * dt / p1 + ph1) + a2 * np.cos(2 * np.pi * dt / p2 + ph2)
                          + ah * np.cos(4 * np.pi * dt / p1 + phh)) + 0.10 * t_norm ** 3 + noise())
            for mode in ("linear", "spline500"):
                lc = _detrend_syn(lc0, y, mode)
                res = _fit(lc, seeds, ("M1", "M1H", "M2"), rng)
                rows.append(_rec(w, kind, f"harmonic_cubic_{mode}", mode, i, lc, "M1_harm_cubic", a1, np.inf, p2 / p1, res))
        elif kind in ("lowamp_coh", "std_coh"):
            a1 = 0.03 if kind == "lowamp_coh" else 0.08
            seeds = {"p1": p1, "p2": p2, "amp1": a1, "amp2": 0.5 * a1, "ratio": p2 / p1}
            ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, 2)
            y = s_vec * (a1 * np.cos(2 * np.pi * dt / p1 + ph1) + 0.5 * a1 * np.cos(2 * np.pi * dt / p2 + ph2)) + noise()
            lc = dict(lc0, y=y)
            res = _fit(lc, seeds, ("M1", "M1H", "M2", "M4"), rng)
            sub = "low_amp_A003_M1" if kind == "lowamp_coh" else "std_A008_M1"
            rows.append(_rec(w, kind, sub, "raw", i, lc, "M1", a1, np.inf, p2 / p1, res))
        else:
            sig = 0.03 if kind.startswith("lowamp") else 0.08
            q = 2.0 if kind.endswith("Q2") else 5.0
            seeds = {"p1": p1, "p2": p2, "amp1": sig, "amp2": 0.5 * sig, "ratio": p2 / p1}
            gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=sig, rho=p1, Q=q), mean=0.0)
            gp.compute(t, diag=diag)
            lc = dict(lc0, y=s_vec * P37.draw_gp_sample(gp, len(t), rng))
            res = _fit(lc, seeds, ("M1", "M1H", "M2", "M4"), rng)
            sub = f"{'low_amp_A003' if sig == 0.03 else 'std_A008'}_M2_Q{int(q)}"
            rows.append(_rec(w, kind, sub, "raw", i, lc, f"M2_Q{int(q)}", sig, q, p2 / p1, res))
    obj = {"elapsed_s": time.time() - t0, "rows": rows}
    _save(ck, obj)
    print(f"  [DONE] {tid}: {len(rows)} rows ({obj['elapsed_s']:.0f}s)", flush=True)
    return obj


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def cp(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    hi1 = 1.0 if k == n else float(beta_dist.ppf(1 - alpha, k + 1, n - k))  # one-sided upper 95%
    return lo, hi, hi1


def summarize(df):
    out = []
    groups = list(df.groupby(["subregime", "window"], sort=False)) + \
        [((s, "POOLED"), g) for s, g in df.groupby("subregime", sort=False)]
    for (sub, win), g in groups:
        n = len(g)
        truth = str(g["truth"].iloc[0])
        r = {"subregime": sub, "window": win, "n": n, "truth": truth,
             "min_ess": float(g["min_ess"].min()), "max_ncall": int(g["max_ncall"].max()),
             "n_hit_maxcall": int(g["hit_maxcall"].sum())}
        metrics = {}
        if truth.startswith("M1"):
            metrics["M1H_recovery"] = int((g["dlnz_M1H_M2"] >= 5).sum())
            metrics["M1H_false_M2"] = int((g["dlnz_M1H_M2"] <= -5).sum())
            if g["dlnz_M1_M2"].notna().any():
                metrics["M1_recovery"] = int((g["dlnz_M1_M2"] >= 5).sum())
                metrics["M1_false_M2"] = int((g["dlnz_M1_M2"] <= -5).sum())
        elif truth.startswith("M2"):
            metrics["M1H_false_positive"] = int((g["dlnz_M1H_M2"] >= 5).sum())
            metrics["M1_false_positive"] = int((g["dlnz_M1_M2"] >= 5).sum())
            metrics["M2_vs_M1H_win"] = int((g["dlnz_M1H_M2"] <= -5).sum())
            metrics["osc_M2_vs_M4"] = int((g["dlnz_M2_M4"] >= 5).sum())
            metrics["Q_resolved"] = int((g["Q_95"] <= g["Q_res"]).sum())
        else:
            metrics["false_oscillation"] = int((g["dlnz_M2_M4"] >= 5).sum())
            metrics["aperiodic_M4_win"] = int((g["dlnz_M2_M4"] <= -5).sum())
        for k, v in metrics.items():
            lo, hi, hi1 = cp(v, n)
            r.update({f"{k}_k": v, f"{k}_rate": v / n, f"{k}_ci95_lo": lo, f"{k}_ci95_hi": hi, f"{k}_ub95_1s": hi1})
        for col in ("dlnz_M1_M2", "dlnz_M1H_M2", "dlnz_M2_M4"):
            if g[col].notna().any():
                r[f"{col}_med"] = float(g[col].median())
                r[f"{col}_min"] = float(g[col].min())
                r[f"{col}_max"] = float(g[col].max())
        out.append(r)
    return pd.DataFrame(out)


def assemble():
    real = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in CK_REAL.glob("*.json")}
    exp_real = {t[0] for t in real_tasks()}
    missing = sorted(exp_real - set(real))
    if missing:
        raise RuntimeError(f"Missing real checkpoints: {missing}")

    rows = []
    for c in ALL12:
        r, row = real[f"M1H__{c}"], COOL.loc[c]
        lz = r["M1H_lnz"]
        rows.append({"canon": c, "target": row["target"], "n_obs": r["n_obs"], "n_bands": r["n_bands"],
                     "detrend_used": row["detrend_used"], "p1_seed": r["p1_seed"], "p2_seed": r["p2_seed"],
                     "lnz_M1H": lz, "lnz_M1H_err": r["M1H_lnz_err"], "occam_M1H": r["M1H_occam"],
                     "lnz_M1_locked": row["lnz_M1"], "lnz_M2_locked": row["lnz_M2"], "lnz_M4_locked": row["lnz_M4"],
                     "dlnz_M1H_M2": lz - row["lnz_M2"], "dlnz_M1H_M1": lz - row["lnz_M1"],
                     "dlnz_M1_M2_locked": row["dlnz_M1_M2"],
                     "P1_50_M1H": r["M1H_P1_50"], "P2_50_M1H": r["M1H_P2_50"],
                     "ess": r["M1H_ess"], "ncall": r["M1H_ncall"], "hit_maxcall": r["M1H_hit_maxcall"]})
    m1h = pd.DataFrame(rows)
    m1h.to_csv(OUT_DIR / "m1h_all12.csv", index=False)

    alt = pd.read_csv(ROOT_STRESS / "alt_models_osc6.csv").set_index("canon")
    rows = []
    for c in OSC6:
        r, row = real[f"M4_2OU__{c}"], COOL.loc[c]
        rows.append({"canon": c, "target": row["target"], "lnz_M4_2OU": r["M4_2OU_lnz"], "lnz_M4_2OU_err": r["M4_2OU_lnz_err"],
                     "lnz_M2_locked": row["lnz_M2"], "lnz_M4_locked": row["lnz_M4"],
                     "dlnz_M2_M4_2OU": row["lnz_M2"] - r["M4_2OU_lnz"], "dlnz_M2_M4_locked": row["dlnz_M2_M4"],
                     "dlnz_M2_M4_OU": alt.loc[c, "dlnz_M2_M4_OU"], "dlnz_M2_M4_Mat52": alt.loc[c, "dlnz_M2_M4_Mat52"],
                     "dlnz_M1_3mode_M2": alt.loc[c, "dlnz_M1_3mode_M2"],
                     "dlnz_M1H_M2": float(m1h.set_index("canon").loc[c, "dlnz_M1H_M2"]),
                     "sig1_50": r["M4_2OU_sig1_50"], "rho1_50": r["M4_2OU_rho1_50"],
                     "sig2_50": r["M4_2OU_sig2_50"], "rho2_50": r["M4_2OU_rho2_50"],
                     "ess": r["M4_2OU_ess"], "ncall": r["M4_2OU_ncall"], "hit_maxcall": r["M4_2OU_hit_maxcall"]})
    two = pd.DataFrame(rows)
    two["min_dlnz_all_red_noise"] = two[["dlnz_M2_M4_locked", "dlnz_M2_M4_OU", "dlnz_M2_M4_Mat52", "dlnz_M2_M4_2OU"]].min(axis=1)
    two.to_csv(OUT_DIR / "m4_2ou_osc6.csv", index=False)

    rows = []
    for c in ALL12:
        r, row = real[f"UNG__{c}"], COOL.loc[c]
        d = {"canon": c, "target": row["target"], "p1_locked": row["p1"], "Q50_locked": row["Q_50"],
             "Q95_locked": row["Q_95"], "Q_res_locked": row["Q_res"], "resolved_Q_locked": bool(row["resolved_Q"]),
             "dlnz_M2_M4_locked": row["dlnz_M2_M4"], "osc_locked": bool(row["oscillatory_vs_M4"]),
             "lnz_M2_unguided": r["M2u_lnz"], "lnz_M4_unguided": r["M4u_lnz"],
             "dlnz_M2_M4_unguided": r["M2u_lnz"] - r["M4u_lnz"],
             "P1_50": r["M2u_P1_50"], "P1_025": r["M2u_P1_025"], "P1_975": r["M2u_P1_975"],
             "P1_shift_pct": 100 * r["P1_shift_frac"], "frac_in_pm3": r["frac_in_pm3"],
             "Q_50": r["M2u_Q_50"], "Q_025": r["M2u_Q_025"], "Q_95": r["M2u_Q_95"], "Q_res": r["Q_res_unguided"],
             "resolved_Q_unguided": r["resolved_Q_unguided"], "osc_unguided": r["osc_unguided"],
             "sigma_50": r["M2u_sigma_50"], "ess": min(r["M2u_ess"], r["M4u_ess"]),
             "ncall": max(r["M2u_ncall"], r["M4u_ncall"]),
             "followup_triggered": r["followup_triggered"]}
        hit = r["M2u_hit_maxcall"] or r["M4u_hit_maxcall"]
        if r["followup_triggered"]:
            d.update({"lnz_M1H_wide": r["M1Hw_lnz"], "dlnz_M1H_wide_M2_unguided": r["M1Hw_lnz"] - r["M2u_lnz"],
                      "P1_50_M1H_wide": r["M1Hw_P1_50"], "P2_50_M1H_wide": r["M1Hw_P2_50"], "ess_M1H_wide": r["M1Hw_ess"]})
            hit = hit or r["M1Hw_hit_maxcall"]
            d["ess"] = min(d["ess"], r["M1Hw_ess"])
        d["hit_maxcall"] = bool(hit)
        rows.append(d)
    ung = pd.DataFrame(rows)
    ung.to_csv(OUT_DIR / "unguided_all12.csv", index=False)

    cal = [json.loads(p.read_text(encoding="utf-8")) for p in CK_CAL.glob("*.json")]
    exp_cal = {t[0] for t in calib_specs()}
    have = {p.stem for p in CK_CAL.glob("*.json")}
    if exp_cal - have:
        raise RuntimeError(f"Missing calib checkpoints: {sorted(exp_cal - have)}")
    df = pd.DataFrame([r for o in cal for r in o["rows"]]).sort_values(["kind", "subregime", "window", "rep_idx"])
    df.to_csv(OUT_DIR / "expanded_calib_v38.csv", index=False)
    summarize(df).to_csv(OUT_DIR / "expanded_calib_v38_summary.csv", index=False)
    cpu = sum(o["elapsed_s"] for o in cal) + sum(v["elapsed_s"] for v in real.values())
    _save(OUT_DIR / "v38_runtime.json", {"n_calib_rows": len(df), "total_worker_cpu_s": cpu})
    print(f"[ASSEMBLED] m1h={len(m1h)} 2ou={len(two)} ung={len(ung)} calib_rows={len(df)}", flush=True)


ROOT_STRESS = V.ROOT / "results" / "validation_v37_stress"


def lpt_shard(tasks, cost, k, n):
    """Longest-processing-time greedy assignment of tasks to n shards."""
    loads = [0.0] * n
    assign = [[] for _ in range(n)]
    for tsk in sorted(tasks, key=cost, reverse=True):
        j = int(np.argmin(loads))
        assign[j].append(tsk)
        loads[j] += cost(tsk)
    return assign[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["real", "calib"])
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to task ids (debug)")
    a = ap.parse_args()
    if a.assemble:
        assemble()
        return
    if a.part == "real":
        tasks = lpt_shard(real_tasks(), lambda x: x[4], a.shard_idx, a.num_shards)
        fn = run_real
    else:
        cal = calib_specs()
        costw = {"IRAS04296+3429": 3.0, "IRAS22223+4327": 2.0, "AFGL2688": 1.0, "IRAS07134+1005": 1.0}
        kindw = {"harm_cubic": 2.5, "null_ou": 1.5, "null_sho035": 1.5}
        tasks = lpt_shard(cal, lambda x: costw[x[1]] * kindw.get(x[2], 1.6), a.shard_idx, a.num_shards)
        fn = run_calib
    if a.only:
        tasks = [x for x in tasks if x[0] in a.only] or [x for x in (real_tasks() if a.part == "real" else calib_specs()) if x[0] in a.only]
    print(f"[v38 {a.part}] shard {a.shard_idx}/{a.num_shards}: {[x[0] for x in tasks]}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for f in as_completed([ex.submit(fn, x) for x in tasks]):
            f.result()
    print(f"[v38 {a.part} shard {a.shard_idx} DONE] {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
