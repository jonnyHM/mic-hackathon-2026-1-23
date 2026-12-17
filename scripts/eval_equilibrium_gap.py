"""Does a Hooke's-law (equilibrium-gap) residual warn earlier than the strain excess? MEASURED on kept fields.
python scripts/eval_equilibrium_gap.py -> results/equilibrium_gap.csv
Detector: z = (residual - median) / (1.4826 MAD) over the ROI per frame, alarm z > 6 for 2 frames (set a
priori, same persistence as the strain warning). Lead = first alarm within 3 nodes of a feature."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dic.fields import Grid  # noqa: E402
from dic.synth import displacement  # noqa: E402
from dic.warning import equilibrium_gap  # noqa: E402
from score_testset import load_case  # noqa: E402

g = Grid()
rows = []
for case in ("T14_weak_spots", "T13_precursor_crack", "T01_uniform", "T02_band"):
    frames, p = load_case(ROOT / "data" / "testset", case)
    f = np.load(ROOT / "results" / f"fields_{case}_gp_dic_scan.npz")
    feats = [(f"weak{i}", s[0] * p.W, s[1] * p.H, s[4]) for i, s in enumerate(p.weak_spots)]
    if p.precursor:
        feats.append(("precursor", p.CRACK_X * p.W, 0.08 * p.H, p.CRACK_T0 - 0.25))
    for src in ("measured", "truth"):
        cnt = np.zeros(g.shape, int); first = {}; false_frames = 0
        for n in range(1, len(frames)):
            if src == "measured":
                U, V = f["U"][n - 1], f["V"][n - 1]
            else:
                U, V = displacement(g.X.astype(float), g.Y.astype(float), n, p)
            r = equilibrium_gap(U, V, g.step)[3:-3, 3:-3]
            med = np.median(r); mad = 1.4826 * np.median(np.abs(r - med)) + 1e-12
            hot = (r - med) / mad > 6
            cnt = np.where(np.pad(hot, 3), cnt + 1, 0)
            alarm = cnt >= 2
            near_any = np.zeros(g.shape, bool)
            for name, x, y, t0 in feats:
                near = np.hypot(g.X - x, g.Y - y) < 3 * g.step
                near_any |= near
                if name not in first and (alarm & near).any():
                    first[name] = n
            if (alarm & ~near_any).any():
                false_frames += 1
        row = dict(case=case, source=src, false_alarm_frames=false_frames,
                   **{f"{k}_first": v for k, v in first.items()},
                   **{f"{nm}_start": round(t0 * (p.n_frames - 1), 1) for nm, _, _, t0 in feats})
        rows.append(row); print(row, flush=True)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "source"), k))
with open(ROOT / "results" / "equilibrium_gap.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
