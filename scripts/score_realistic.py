"""Score methods on the SEM-like synthetic sequences (data/realistic, made by make_realistic.py).
python scripts/score_realistic.py [methods] -> results/realistic_summary.csv (+ per-frame csv)
Node grid: 16 px step, 48 px margin (as for the real images)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.bench import run  # noqa: E402
from dic.fields import Grid  # noqa: E402
from dic.synth import SeqParams  # noqa: E402

methods = (sys.argv[1] if len(sys.argv) > 1 else
           "dis_flow_scan,gp_dic_scan,mixed_res_dic_small_scan,full_dic_warm_scan").split(",")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
rows, summ = [], []
CASES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["x2500_like", "sem1000x_like"]
for name in CASES:
    frames = np.load(ROOT / "data" / "realistic" / f"{name}.npz")["frames"]
    meta = json.loads((ROOT / "data" / "realistic" / f"{name}.json").read_text())
    drift = np.array(meta.pop("drift")); meta.pop("noise_grey", None)
    meta["weak_spots"] = tuple(tuple(w) for w in meta["weak_spots"])
    p = SeqParams(**meta); p.drift = drift
    g = Grid(H=p.H, W=p.W, step=16, margin=48)
    for m in methods:
        rr = run(m, frames, p, g)
        for r in rr:
            r["case"] = name
        rows += rr
        s = dict(case=name, method=m)
        for c in ("ms", "frac_subsets", "disp_rmse_all", "disp_rmse_smooth", "disp_rmse_band", "disp_rmse_crack", "eeq_rmse_all", "cover90"):
            v = np.array([r.get(c, np.nan) for r in rr], float)
            s[c] = round(float(np.nanmean(v)), 5) if np.isfinite(v).any() else ""
        summ.append(s); print(s, flush=True)
keys = sorted({k for r in rows for k in r})
with open(ROOT / "results" / f"realistic_frames{TAG}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
with open(ROOT / "results" / f"realistic_summary{TAG}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(summ[0])); w.writeheader(); w.writerows(summ)
