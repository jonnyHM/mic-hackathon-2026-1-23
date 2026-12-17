"""Crack-tip forecast for focused SEM acquisition, scored on held-out crack cases (MEASURED).
Per image after the crack is first flagged: current tip error (px), forecast tip error 3 images ahead (px) vs the
true tip then, and whether the true tip 3 images ahead lies inside the focus window (dic.crackpath). Also the window
area as a fraction of the frame. Truth: crack along x = CRACK_X * W from the top edge, tip y from dic.synth.crack_state.
Writes results/crackpath.csv and results/crackpath_summary.json.
Usage: python scripts/eval_crackpath.py [case ...]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dic.api import LiveDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.crackpath import CrackTracker  # noqa: E402
from dic.synth import crack_state, load_of  # noqa: E402
from score_testset import load_case  # noqa: E402

K = 3


def main():
    cases = sys.argv[1:] or ["T03_crack", "T04_combined", "T13_precursor_crack", "T08_sem_drift_scan"]
    rows, summ = [], {}
    for case in cases:
        frames, p = load_case(str(ROOT / "data" / "testset"), case)
        live = LiveDIC(frames[0], cfg=load_cfg())
        tr = CrackTracker(live.grid.xs, live.grid.ys, horizon=K)
        preds = {}
        for n in range(1, len(frames)):
            o = live(frames[n])
            r = tr.update(n, o["crack"], o["exx"], o["eyy"], o["exy"], z=o["warning_z"])
            ty = crack_state(load_of(n, p), p)[0]
            row = dict(case=case, frame=n, true_tip_y=round(ty, 1), flagged=r is not None)
            if r is not None:
                row.update(tip_x=round(r["tip"][0], 1), tip_y=round(r["tip"][1], 1),
                           tip_err=round(float(np.hypot(r["tip"][0] - p.CRACK_X * p.W, r["tip"][1] - ty)), 1),
                           speed=round(r["speed"], 1), win_frac=round((r["window"][2] - r["window"][0]) *
                                                                       (r["window"][3] - r["window"][1]) / (p.W * p.H), 3))
                preds[n] = r
            if n - K in preds:  # score the forecast made K images ago
                q = preds[n - K]; x0, y0, x1, y1 = q["window"]
                tx = p.CRACK_X * p.W
                row["fc_err"] = round(float(np.hypot(q["forecast"][0] - tx, q["forecast"][1] - ty)), 1)
                row["persist_err"] = round(float(np.hypot(q["tip"][0] - tx, q["tip"][1] - ty)), 1)  # "tip stays"
                row["in_window"] = bool(x0 <= tx <= x1 and y0 <= ty <= y1)
            rows.append(row)
        sc = [r for r in rows if r["case"] == case and "fc_err" in r]
        fl = [r for r in rows if r["case"] == case and r["flagged"]]
        onset = next((r["frame"] for r in rows if r["case"] == case and r["true_tip_y"] > 0), None)
        summ[case] = dict(onset=onset, first_flag=fl[0]["frame"] if fl else None, n_scored=len(sc),
                          tip_err_median=float(np.median([r["tip_err"] for r in fl])) if fl else None,
                          fc_err_median=float(np.median([r["fc_err"] for r in sc])) if sc else None,
                          persist_err_median=float(np.median([r["persist_err"] for r in sc])) if sc else None,
                          in_window=float(np.mean([r["in_window"] for r in sc])) if sc else None,
                          win_frac_mean=float(np.mean([r["win_frac"] for r in fl])) if fl else None)
        print(case, summ[case], flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "frame"), k))
    with open(ROOT / "results" / "crackpath.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    (ROOT / "results" / "crackpath_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
