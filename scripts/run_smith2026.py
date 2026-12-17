"""Real in-situ SEM sequence with no ground truth: Smith et al., Ultramicroscopy 280 (2026) 114244, open data
(Zenodo 10.5281/zenodo.16633511, CC BY 4.0), case study 1 (Ti alloy, nano-speckle HRDIC, BSE).
One field (Field_5_5, 2048 x 2048 px) at 12 load steps: step 0 is the reference.
Download (about 31 MB, needs zenodo.org): see docs/DETAILS.md; files go to data/real/smith2026/stepNN_F55.tif.

No ground truth: classical full DIC (cold start, same subset size) is the reference. Per step we report runtime,
share of subsets correlated, agreement with full DIC on the 90 % of nodes with the best full-DIC ZNCC, mean exx/eyy
(virtual extensometer) and mean confidence. Ours = LiveDIC (frozen settings, CLI defaults) run in load order; ours_livedic_noscancorr = same
without the row-wise scan correction (like-for-like with full DIC, which has none).
Writes results/smith2026.csv (numbers only)."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.api import LiveDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.fields import FullDIC, Grid, OpticalFlow, strain_from_grid  # noqa: E402

D = ROOT / "data" / "real" / "smith2026"
FIELD = sys.argv[1] if len(sys.argv) > 1 else "F55"  # held-out test fields: F55, F26, F95
files = sorted(D.glob(f"step*_{FIELD}.tif"))
frames = [tifffile.imread(f).astype(np.float32) for f in files]
H, W = frames[0].shape
STEP, MARGIN = 16, 72
cfg = load_cfg()
M = cfg.M
g = Grid(H=H, W=W, step=STEP, margin=MARGIN)
live = LiveDIC(frames[0], pixel_size_um=1.0, step=STEP, margin=MARGIN, cfg=cfg)
live_nsc = LiveDIC(frames[0], pixel_size_um=1.0, step=STEP, margin=MARGIN, cfg=cfg, scan_correct=False)
assert live.grid.shape == g.shape
full = FullDIC(frames[0].astype(np.uint8), g, M=M, warm=False, radius=12)
dis = OpticalFlow(frames[0].astype(np.uint8), g, "dis")
rows = []
for f, cur in zip(files[1:], frames[1:]):
    F = full(cur.astype(np.uint8))
    o = live(cur)
    o2 = live_nsc(cur)
    Dd = dis(cur.astype(np.uint8))
    good = F["zncc"] >= np.quantile(F["zncc"], 0.1)
    exxF, eyyF, _, _ = strain_from_grid(F["U"], F["V"], g.step)
    for name, U, V, ms, ns, conf in (("classical_full_dic", F["U"], F["V"], F["ms"], g.n, None),
                                     ("ours_livedic", o["u_px"], o["v_px"], o["runtime_ms"], o["n_subsets"], o["confidence"]),
                                     ("ours_livedic_noscancorr", o2["u_px"], o2["v_px"], o2["runtime_ms"], o2["n_subsets"], o2["confidence"]),
                                     ("dis_flow", Dd["U"], Dd["V"], Dd["ms"], 0, None)):
        e = np.hypot(U - F["U"], V - F["V"])
        exx, eyy, _, _ = strain_from_grid(U, V, g.step)
        rows.append(dict(step=f.name[4:6], method=name, nodes=g.n, ms=round(float(ms), 1), frac_subsets=round(ns / g.n, 3),
                         agree_rmse_px=round(float(np.sqrt(np.nanmean(e[good] ** 2))), 4),
                         agree_median_px=round(float(np.nanmedian(e[good])), 4),
                         mean_exx_pct=round(float(np.nanmean(exx[good]) * 100), 3),
                         mean_eyy_pct=round(float(np.nanmean(eyy[good]) * 100), 3),
                         exx_diff_vs_full_rms_pct=round(float(np.sqrt(np.nanmean(((exx - exxF)[good]) ** 2)) * 100), 3),
                         mean_rigid_u_px=round(float(np.nanmean(U[good])), 2), mean_rigid_v_px=round(float(np.nanmean(V[good])), 2),
                         full_zncc_median=round(float(np.median(F["zncc"])), 3),
                         mean_conf=round(float(np.nanmean(conf)), 3) if conf is not None else ""))
        print(rows[-1], flush=True)
    with open(ROOT / "results" / ("smith2026.csv" if FIELD == "F55" else f"smith2026_{FIELD}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
