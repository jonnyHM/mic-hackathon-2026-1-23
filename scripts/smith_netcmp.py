"""Network comparison on the held-out Smith et al. 2026 fields (Zenodo 10.5281/zenodo.16633511, CC BY 4.0).
Per step: full DIC (cold, reference), the default network (ai_dic) and the GPU-trained network (ai_dic_gpu),
both without scan correction. Reports agreement with full DIC, runtime and the network's confidence, plus the
share of nodes whose 90 % bound (from sigma) covers the full-DIC value. Usage: python scripts/smith_netcmp.py F55
Writes results/smith2026_netcmp_<FIELD>.csv. The GPU weights are in models/"""
import csv
import sys
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.bench import aidic, load_cfg  # noqa: E402
from dic.fields import FullDIC, Grid, strain_from_grid  # noqa: E402

FIELD = sys.argv[1] if len(sys.argv) > 1 else "F55"
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
files = sorted((ROOT / "data" / "real" / "smith2026").glob(f"step*_{FIELD}.tif"))
frames = [tifffile.imread(f) for f in files]
H, W = frames[0].shape
g = Grid(H=H, W=W, step=16, margin=72)
cfg = load_cfg()
full = FullDIC(frames[0].astype(np.uint8), g, M=cfg.M, warm=False, radius=12)
nets = {"ai_dic_default": aidic(frames[0], g), "ai_dic_gpu": aidic(frames[0], g, tag="_gpu"),
        "ai_dic_gpu_ls": aidic(frames[0], g, tag="_gpu_ls")}
rows = []
for f, cur in zip(files[1:], frames[1:]):
    F = full(cur.astype(np.uint8))
    good = F["zncc"] >= np.quantile(F["zncc"], 0.1)
    exxF = strain_from_grid(F["U"], F["V"], g.step)[0]
    for name, net in nets.items():
        r = net(cur)
        e = np.hypot(r["U"] - F["U"], r["V"] - F["V"])
        exx = strain_from_grid(r["U"], r["V"], g.step)[0]
        sig = r.get("sigma")
        cov = float(np.mean((e <= 2.146 * sig)[good])) if sig is not None else np.nan
        rows.append(dict(field=FIELD, step=f.name[4:6], method=name, ms=round(float(r["ms"]), 1),
                         agree_rmse_px=round(float(np.sqrt(np.nanmean(e[good] ** 2))), 4),
                         agree_median_px=round(float(np.nanmedian(e[good])), 4),
                         mean_exx_full_pct=round(float(np.nanmean(exxF[good]) * 100), 3),
                         mean_exx_pct=round(float(np.nanmean(exx[good]) * 100), 3),
                         exx_diff_rms_pct=round(float(np.sqrt(np.nanmean(((exx - exxF)[good]) ** 2)) * 100), 3),
                         mean_conf=round(float(np.nanmean(r["conf"])), 3), cover90=round(cov, 3)))
        print(rows[-1], flush=True)
with open(ROOT / "results" / f"smith2026_netcmp{TAG}_{FIELD}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
