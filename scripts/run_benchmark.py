"""Benchmark full DIC, optical flow and adaptive GP-DIC on the synthetic load sequence against ground truth.

Usage:  python scripts/run_benchmark.py [--methods a,b,...] [--seed 0] [--tag name]
Writes results/bench_<tag>.csv (one row per method x frame) and results/fields_<method>.npz.
Calibration (conformal sigma scale, ZNCC->sigma table) is read from results/calibration.json if present
(made by scripts/calibrate.py on seed 1, which has a different speckle, band and crack geometry).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.bench import METHODS, RES, run  # noqa: E402
from dic.fields import Grid  # noqa: E402
from dic.synth import params_for  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="seed0")
    ap.add_argument("--keep", action="store_true", help="save per-frame fields for the demo")
    a = ap.parse_args()
    d = np.load(ROOT / "data" / f"seq_seed{a.seed}.npz")
    frames, p, g = d["frames"], params_for(a.seed), Grid()
    rows = []
    for m in a.methods.split(","):
        rows += run(m, frames, p, g, keep=a.keep)
    out = RES / f"bench_{a.tag}.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("method", "frame", "load"), k))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
