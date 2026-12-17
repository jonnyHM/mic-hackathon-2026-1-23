"""Tune the early-warning thresholds on a separate tuning set (data/tuneset, seeds 9100+i, REP=9), never on the
held-out test set. LiveDIC runs once per case; the inputs of the warning step (U, V, sigma, crack) are cached and the
warning is replayed for every threshold set (the watch-suspects feedback stays as in the cached run).

Score per setting (lower is better):
  sum over targets (weak spots, crack) of detection delay in frames after the target starts (missed = 30)
  + FA_WEIGHT * false-alarm frames over all cases.
Writes results/warning_tuning.csv and prints the best settings.

Usage: python scripts/tune_warning.py [--testset data/tuneset]
"""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dic.api import LiveDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.warning import EarlyWarning  # noqa: E402
from eval_warning import features, near_band  # noqa: E402
from score_testset import load_case  # noqa: E402

CASES = ["T13_precursor_crack", "T14_weak_spots", "T09_pattern_loss", "T01_uniform", "T04_combined"]
FA_WEIGHT = 2.0
GRID = dict(z_thr=[3.0, 3.5, 4.0, 5.0], min_excess=[0.002, 0.003, 0.004], persist=[1, 2, 3],
            cusum_k=[0.0005, 0.001, 0.002], cusum_h=[0.003, 0.005, 0.008])


def cache_case(testset, case):
    frames, p = load_case(testset, case)
    live = LiveDIC(frames[0], cfg=load_cfg())
    rec = []
    w = live.warn

    def wrapped(U, V, sigma=None, crack=None, _w=w):
        rec.append((U.copy(), V.copy(), None if sigma is None else sigma.copy(), None if crack is None else crack.copy()))
        return EarlyWarning.__call__(_w, U, V, sigma, crack)
    live.warn = type("W", (), {"__call__": staticmethod(wrapped)})()
    for n in range(1, len(frames)):
        live(frames[n])
    return dict(p=p, rec=rec, xs0=live.grid.xs[0], ys0=live.grid.ys[0], step=live.grid.step, n=len(frames))


def evaluate(c, params):
    p, feats = c["p"], features(c["p"])
    ew = EarlyWarning(c["step"], **params)
    first = {f[0]: None for f in feats}
    fa = 0
    for i, (U, V, s, cr) in enumerate(c["rec"]):
        n = i + 1
        o = ew(U, V, s, cr)
        bad = False
        for r in o["regions"]:
            x = c["xs0"] + r["col"] * c["step"]; y = c["ys0"] + r["row"] * c["step"]
            hit = near_band(p, x, y)
            for name, kind, fx, fy, _ in feats:
                if np.hypot(x - fx, y - fy) < 40 or (kind == "crack" and abs(x - fx) < 40 and y < p.H * 0.5):
                    hit = True
                    first[name] = first[name] or n
            bad |= not hit
        fa += bad
    delays = {}
    for name, kind, fx, fy, ts in feats:
        t0 = int(np.ceil(ts * (p.n_frames - 1)))
        delays[name] = (first[name] - t0) if first[name] is not None else 30
    return delays, fa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT / "data" / "tuneset"))
    a = ap.parse_args()
    cached = {}
    for case in CASES:
        cached[case] = cache_case(a.testset, case)
        print("cached", case, flush=True)
    keys = list(GRID)
    rows = []
    for vals in itertools.product(*GRID.values()):
        prm = dict(zip(keys, vals))
        tot_delay, tot_fa, detail = 0.0, 0, {}
        for case, c in cached.items():
            d, fa = evaluate(c, prm)
            tot_fa += fa
            for k, v in d.items():
                tot_delay += v
                detail[f"{case[:3]}_{k}"] = v
            detail[f"{case[:3]}_fa"] = fa
        rows.append(dict(prm, score=tot_delay + FA_WEIGHT * tot_fa, delay=tot_delay, fa=tot_fa, **detail))
    rows.sort(key=lambda r: r["score"])
    with open(ROOT / "results" / "warning_tuning.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    default = next(r for r in rows if r["z_thr"] == 4.0 and r["min_excess"] == 0.004 and r["persist"] == 2
                   and r["cusum_k"] == 0.001 and r["cusum_h"] == 0.005)
    print("default:", default)
    for r in rows[:5]:
        print(r)


if __name__ == "__main__":
    main()
