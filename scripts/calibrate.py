"""Calibrate the adaptive GP-DIC uncertainties on a separate sequence (seed 1: other speckle, drift, band and
crack geometry). Split conformal, 90 % level:
- GP nodes (not correlated): sigma_scale = q90(|error| / gp_std) / sqrt(2 ln 10)
  (for an isotropic 2-D Gaussian, |e| <= sigma * sqrt(2 ln 10) with probability 0.9);
- correlated nodes: sigma per ZNCC bin = q90(|error| in bin) / sqrt(2 ln 10).
Writes results/calibration.json."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.adaptive import AdaptiveConfig, AdaptiveGPDIC  # noqa: E402
from dic.fields import Grid  # noqa: E402
from dic.synth import displacement, near_crack, params_for  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
K = np.sqrt(2 * np.log(10))
d = np.load(ROOT / "data" / f"seq_seed{SEED}.npz")
frames, p, g = d["frames"], params_for(SEED), Grid()
algo = AdaptiveGPDIC(frames[0], g, AdaptiveConfig(budget=0.25, meas_model="noise", meas_kappa=1.0))
ratio, zs, errs, nr = [], [], [], []
for n in range(1, len(frames)):
    r = algo(frames[n])
    u, v = displacement(g.X.astype(float), g.Y.astype(float), n, p)
    e = np.hypot(r["U"] - u, r["V"] - v)
    valid = ~near_crack(g.X.astype(float), g.Y.astype(float), n, p, 15)
    um = valid & ~r["measured"]
    ratio.append(e[um] / np.hypot(r["sd"][um], 1e-4))
    mm = valid & r["measured"]
    zs.append(r["zncc"][mm]); errs.append(e[mm])
    nr.append(e[mm] / algo._meas_sigma(np.nan_to_num(r["zncc"], nan=1.0))[mm])  # kappa = 1 here
    print(f"frame {n}", end="\r")
ratio = np.concatenate(ratio); zs = np.concatenate(zs); errs = np.concatenate(errs); nr = np.concatenate(nr)
kappa = float(np.quantile(nr, 0.9) / K)
scale = float(np.quantile(ratio, 0.9) / K)
bins = [0.0, 0.95, 0.985, 0.995]
table = []
for lo, hi in zip(bins, bins[1:] + [1.01]):
    m = (zs >= lo) & (zs < hi)
    if m.sum() >= 20:
        table.append([lo, float(np.quantile(errs[m], 0.9) / K), int(m.sum())])
out = dict(seed=SEED, sigma_scale=scale, meas_kappa=kappa, meas_sigma=[t[:2] for t in table], counts=[t[2] for t in table],
           n_gp_nodes=int(ratio.size))
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "calibration.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
