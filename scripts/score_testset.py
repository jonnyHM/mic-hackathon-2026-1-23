"""Score methods on the held-out test set.
python scripts/score_testset.py [--testset data/testset] [--methods gp_dic,full_dic_warm,...] [--cases T01_uniform,...]
Writes results/testset_frames.csv (method x case x frame) and results/testset_summary.csv + .md (means over
frames). Region masks: crack zone, band zone, smooth (see dic.bench.regions); 'all' excludes the crack zone.
To score your own method, add it to dic.bench.METHODS: a callable built from (reference image, Grid) that
maps the current image to a dict with U, V (node displacements, px), zncc, ms, n_subsets, iters, measured.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.bench import METHODS, RES, run  # noqa: E402
from dic.fields import Grid  # noqa: E402
from dic.synth import SeqParams  # noqa: E402
from dic.testset import CASES  # noqa: E402


def load_case(folder, name):
    d = np.load(Path(folder) / f"{name}.npz")
    meta = json.loads((Path(folder) / f"{name}.json").read_text())
    drift = np.array(meta.pop("drift")); meta.pop("description", None)
    p = SeqParams(**meta); p.drift = drift
    return d["frames"], p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT / "data" / "testset"))
    ap.add_argument("--methods", default="full_dic_warm,full_dic_warm_M8,farneback_flow,dis_flow,gp_dic")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    g = Grid()
    rows = []
    for case in a.cases.split(","):
        frames, p = load_case(a.testset, case)
        for m in a.methods.split(","):
            for r in run(m, frames, p, g, keep=a.keep, tag=f"{case}_"):
                r["case"] = case
                rows.append(r)
    keys = ["case"] + sorted({k for r in rows for k in r if k != "case"},
                             key=lambda k: (k not in ("method", "frame", "load"), k))
    with open(RES / f"testset_frames{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    cols = ["ms", "frac_subsets", "disp_rmse_all", "disp_rmse_smooth", "disp_rmse_band", "disp_rmse_crack",
            "eeq_rmse_all", "cover90"]
    summ = []
    for case in dict.fromkeys(r["case"] for r in rows):
        for m in dict.fromkeys(r["method"] for r in rows):
            sel = [r for r in rows if r["case"] == case and r["method"] == m]
            if not sel:
                continue
            s = dict(case=case, method=m)
            for c in cols:
                v = np.array([r.get(c, np.nan) for r in sel], float)
                s[c] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            summ.append(s)
    with open(RES / f"testset_summary{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["case", "method"] + cols); w.writeheader(); w.writerows(summ)
    md = ["| case | method | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for s in summ:
        md.append(f"| {s['case']} | {s['method']} | " + " | ".join(
            "-" if not np.isfinite(s[c]) else (f"{s[c]:.0f}" if c == "ms" else f"{s[c]:.4f}") for c in cols) + " |")
    (RES / f"testset_summary{a.tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
