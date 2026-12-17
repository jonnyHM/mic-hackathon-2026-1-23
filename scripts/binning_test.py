"""'Fewer pixels to analyse': bin the images b x b (block mean) before DIC, keep the same physical node positions
and subset size, scale displacements back. Error vs the analytic truth, held-out cases.
python scripts/binning_test.py [cases] -> results/binning.csv"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dic.adaptive import AdaptiveGPDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.fields import FullDIC, Grid, OpticalFlow, strain_from_grid, equivalent_strain  # noqa: E402
from dic.synth import displacement, gt_strain, near_crack  # noqa: E402
from score_testset import load_case  # noqa: E402


def binned(f, b):
    H, W = f.shape
    return f[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b).mean((1, 3)).astype(np.float32) if b > 1 else f.astype(np.float32)


cases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["T04_combined", "T05_noise_high"]
rows = []
for case in cases:
    frames, p = load_case(ROOT / "data" / "testset", case)
    for b in (1, 2, 4):
        fb = [binned(f, b) for f in frames]
        H, W = fb[0].shape
        g = Grid(H=H, W=W, step=8 // b, margin=28 // b)
        M = 15 // b
        Xo = b * g.X + (b - 1) / 2; Yo = b * g.Y + (b - 1) / 2
        algos = {"full_dic": FullDIC(fb[0], g, M=M, warm=True),
                 "dis_flow": OpticalFlow(np.round(fb[0]).astype(np.uint8), g, "dis")}
        for name, algo in algos.items():
            errs, eerr, ms = [], [], []
            for n in range(1, len(fb)):
                x = np.round(fb[n]).astype(np.uint8) if name == 'dis_flow' else fb[n]
                t0 = time.perf_counter(); r = algo(x); ms.append((time.perf_counter() - t0) * 1e3)
                u, v = displacement(Xo, Yo, n, p)
                ok = ~near_crack(Xo, Yo, n, p, 15 + 8)
                e = np.hypot(b * r["U"] - u, b * r["V"] - v)[ok]
                errs.append(np.sqrt(np.mean(e ** 2)))
                ex, ey, exy, eeq = strain_from_grid(b * r["U"], b * r["V"], 8.0)
                tx, ty, txy = gt_strain(Xo, Yo, n, p)
                eerr.append(np.sqrt(np.mean((eeq - equivalent_strain(tx, ty, txy))[ok] ** 2)))
            row = dict(case=case, bin=b, method=name, image_px=H * W, subset_px=2 * M + 1,
                       ms=round(float(np.mean(ms)), 1), disp_rmse_px=round(float(np.mean(errs)), 4),
                       eeq_rmse=round(float(np.mean(eerr)), 5))
            rows.append(row); print(row, flush=True)
with open(ROOT / "results" / "binning.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
