#!/usr/bin/env python3
"""A5 clean-room reproducibility check.

--refit [CANON]  Copy ONLY the archived pipeline file and the archived prepared
                 state (results/v37/prepared/) into a fresh temporary directory,
                 run the archived v3.7 `--stage cool` code path for one star, and
                 compare its posterior medians and evidences with results/v37/.
                 Writes results/validation_v38_final/cleanroom_refit_<CANON>.json.

--paper          Rebuild paper/macros.tex, paper/tables/*.tex and
                 results/paper_tables_mrt/ into a temporary copy of the repo from
                 the archived CSV/JSON files, and require byte-identical output
                 to the committed files. Writes cleanroom_paper_regen.json.
"""

import argparse
import filecmp
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "validation_v38_final"
OUT.mkdir(parents=True, exist_ok=True)

# dynesty Monte Carlo tolerances (nlive=250, dlogz=0.15; single-run ln Z scatter ~0.2-0.4 nats)
TOL = {"lnz_abs": 1.5, "dlnz_abs": 2.0, "sigma_rel": 0.10, "Q_rel": 0.20}


def refit(canon):
    cool = pd.read_csv(ROOT / "results" / "v37" / "results" / "cool_sample_results.csv").set_index("canon")
    with tempfile.TemporaryDirectory(prefix="cleanroom_v37_") as td:
        td = Path(td)
        (td / "pipeline").mkdir()
        shutil.copy2(ROOT / "pipeline" / "kaggle_q1_postagb_pipeline_v37.py", td / "pipeline")
        shutil.copytree(ROOT / "results" / "v37" / "prepared", td / "q1_postagb_output" / "prepared")
        state = json.loads((td / "q1_postagb_output" / "prepared" / "prepared_state.json").read_text(encoding="utf-8"))
        keys = sorted(p.stem for p in (td / "q1_postagb_output" / "prepared" / "cool_lcs").glob("*.parquet"))
        idx = keys.index(canon)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cmd = [sys.executable, "-u", "pipeline/kaggle_q1_postagb_pipeline_v37.py", "--stage", "cool",
               "--shard-idx", str(idx), "--num-shards", str(len(keys))]
        print("[cleanroom]", " ".join(cmd), "in", td, flush=True)
        subprocess.run(cmd, cwd=td, env=env, check=True)
        rec = json.loads((td / "q1_postagb_output" / "checkpoints" / f"{canon}.json").read_text(encoding="utf-8"))
        del state

    ref = cool.loc[canon]
    checks = {}
    for k in ("lnz_M0", "lnz_M1", "lnz_M1_AM", "lnz_M2", "lnz_M3", "lnz_M4"):
        checks[k] = (rec[k], float(ref[k]), abs(rec[k] - ref[k]) <= TOL["lnz_abs"])
    for k in ("dlnz_M1_M2", "dlnz_M2_M4"):
        checks[k] = (rec[k], float(ref[k]), abs(rec[k] - ref[k]) <= TOL["dlnz_abs"])
    checks["sigma_50"] = (rec["sigma_50"], float(ref["sigma_50"]), abs(rec["sigma_50"] / ref["sigma_50"] - 1) <= TOL["sigma_rel"])
    checks["Q_50"] = (rec["Q_50"], float(ref["Q_50"]), abs(rec["Q_50"] / ref["Q_50"] - 1) <= TOL["Q_rel"])
    for k in ("p1", "p2", "n_obs", "detrend_used"):
        checks[k] = (rec[k], ref[k] if not hasattr(ref[k], "item") else ref[k].item(),
                     (rec[k] == ref[k]) if isinstance(rec[k], str) else abs(float(rec[k]) - float(ref[k])) < 1e-6)
    checks["oscillatory_vs_M4"] = (rec["oscillatory_vs_M4"], bool(ref["oscillatory_vs_M4"]), rec["oscillatory_vs_M4"] == bool(ref["oscillatory_vs_M4"]))
    checks["resolved_Q"] = (rec["resolved_Q"], bool(ref["resolved_Q"]), rec["resolved_Q"] == bool(ref["resolved_Q"]))
    passed = all(c[2] for c in checks.values()) and not rec["any_hit_maxcall"]
    out = {"canon": canon, "tolerances": TOL, "runtime_s": rec["runtime_s"], "any_hit_maxcall": rec["any_hit_maxcall"],
           "checks": {k: {"refit": v[0], "archived": v[1], "pass": bool(v[2])} for k, v in checks.items()},
           "PASS": bool(passed)}
    (OUT / f"cleanroom_refit_{canon}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))
    return passed


PAPER_GENERATED = ["paper/macros.tex", "paper/tables", "results/paper_tables_mrt"]


def paper_regen(builder):
    with tempfile.TemporaryDirectory(prefix="cleanroom_paper_") as td:
        td = Path(td)
        for d in ("scripts", "results", "paper", "pipeline"):
            shutil.copytree(ROOT / d, td / d, ignore=shutil.ignore_patterns("ckpt_*", "_pipeline_cwd", "__pycache__", "*.pdf", "*.aux", "*.log"))
        for rel in PAPER_GENERATED:
            p = td / rel
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
        subprocess.run([sys.executable, "-u", f"scripts/{builder}", "--no-compile"], cwd=td, check=True)
        diffs = []
        for rel in PAPER_GENERATED:
            a, b = ROOT / rel, td / rel
            if a.is_dir():
                cmp = filecmp.dircmp(a, b)
                stack = [(cmp, rel)]
                while stack:
                    c, r = stack.pop()
                    diffs += [f"{r}/{f}" for f in c.diff_files + c.left_only + c.right_only]
                    for f in c.common_files:
                        if not filecmp.cmp(Path(c.left) / f, Path(c.right) / f, shallow=False):
                            diffs.append(f"{r}/{f}")
                    stack += [(sc, f"{r}/{n}") for n, sc in c.subdirs.items()]
            elif not filecmp.cmp(a, b, shallow=False):
                diffs.append(rel)
    diffs = sorted(set(diffs))
    out = {"builder": builder, "compared": PAPER_GENERATED, "differences": diffs, "PASS": not diffs}
    (OUT / "cleanroom_paper_regen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return not diffs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", nargs="?", const="AFGL2688")
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--builder", default="build_paper_final_v38.py")
    a = ap.parse_args()
    ok = True
    if a.refit:
        ok &= refit(a.refit)
    if a.paper:
        ok &= paper_regen(a.builder)
    sys.exit(0 if ok else 1)
