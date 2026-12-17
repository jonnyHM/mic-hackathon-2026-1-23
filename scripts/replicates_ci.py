"""Mean and 95 % confidence interval over test-set replicates (rep0 = data/testset, rep1/rep2 = jittered copies).

Reads results/testset_summary*.csv, picks for every (rep, case, method) the latest file that has it, and writes
results/replicates_ci.md / .csv. CI = mean +- t(0.975, n-1) * sd / sqrt(n) over the replicates of each case.

Usage: python scripts/replicates_ci.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ["full_dic_warm_scan", "gp_dic_flowprior_scan", "gp_dic_flowprior_raw_scan", "mixed_flow_scan", "ai_dic_scan", "dis_flow_scan"]
COLS = ["disp_rmse_all", "disp_rmse_smooth", "disp_rmse_band", "ms", "frac_subsets"]


def _order(f):
    """Later runs override earlier ones: order by the commit that added the file (not mtime, which a
    fresh checkout resets), uncommitted files last, the T10 re-render (t10fix) after everything."""
    import subprocess
    t = subprocess.run(["git", "log", "-1", "--format=%ct", "--", os.path.relpath(f, ROOT)], cwd=ROOT,
                       capture_output=True, text=True).stdout.strip()
    return ("t10fix" in f, int(t) if t else 2**62, os.path.basename(f))


def load():
    rows = []
    files = sorted(glob.glob(os.path.join(ROOT, "results", "testset_summary*.csv")), key=_order)
    for f in files:
        tag = os.path.basename(f)[len("testset_summary"):-4]
        rep = 1 if tag.startswith("_rep1") else 2 if tag.startswith("_rep2") else 0
        d = pd.read_csv(f)
        d = d[d.method.isin(METHODS)].copy()
        d["rep"] = rep
        d["order"] = files.index(f)
        rows.append(d)
    d = pd.concat(rows)
    return d.sort_values("order").groupby(["rep", "case", "method"]).last().reset_index()


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (x.mean() if len(x) else np.nan), np.nan, len(x)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)), len(x)


def main():
    d = load()
    out = []
    for (case, m), g in d.groupby(["case", "method"]):
        r = dict(case=case, method=m, n_reps=len(g))
        for c in COLS:
            r[c], r[c + "_ci"], _ = ci(g[c])
        out.append(r)
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(ROOT, "results", "replicates_ci.csv"), index=False)
    lines = ["# Test-set replicates: mean +- 95 % CI over n replicates (MEASURED)", "",
             "rep0 = data/testset (seeds 100-113); rep1/rep2 = seeds 1000*rep+100+i with jittered band/crack geometry.",
             "Displacement RMSE in px, runtime in ms per frame (CPU, contended when several jobs ran).", "",
             "| case | method | n | RMSE all | RMSE smooth | RMSE band | ms/frame | subsets |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda v, e, k=4: f"{v:.{k}f}" + ("" if not np.isfinite(e) else f" +- {e:.{k}f}")  # noqa: E731
    for _, r in t.sort_values(["case", "method"]).iterrows():
        lines.append(f"| {r.case} | {r.method} | {r.n_reps} | {f(r.disp_rmse_all, r.disp_rmse_all_ci)} | "
                     f"{f(r.disp_rmse_smooth, r.disp_rmse_smooth_ci)} | {f(r.disp_rmse_band, r.disp_rmse_band_ci)} | "
                     f"{f(r.ms, r.ms_ci, 0)} | {f(r.frac_subsets, r.frac_subsets_ci, 2)} |")
    # method-level summary: per replicate, mean over cases; then CI over replicates
    base = sorted(set(d[d.rep == 1].case))  # the 14 replicated cases
    lines += ["", "## Mean over the replicated cases, CI over replicates", "",
              "T10 (15 % strain) is listed apart: reference-mode full DIC loses track there (tens of px) and would dominate.",
              "", "| method | n reps | RMSE, cases without T10 | RMSE T10 | ms/frame |", "|---|---|---|---|---|"]
    for m in METHODS:
        dm = d[(d.method == m) & d.case.isin(base)]
        g = dm[dm.case != "T10_large_deformation"].groupby("rep").agg(rmse=("disp_rmse_all", "mean"),
                                                                      ms=("ms", "mean"), n=("case", "count"))
        g = g[g.n == len(base) - 1]
        if len(g) == 0:
            continue
        t10 = dm[dm.case == "T10_large_deformation"].groupby("rep").disp_rmse_all.mean().reindex(g.index)
        a, ae, n = ci(g.rmse); b, be, _ = ci(g.ms); c, ce, _ = ci(t10)
        lines.append(f"| {m} | {n} | {f(a, ae)} | {f(c, ce, 3)} | {f(b, be, 0)} |")
    open(os.path.join(ROOT, "results", "replicates_ci.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-8:]))


if __name__ == "__main__":
    sys.exit(main())
