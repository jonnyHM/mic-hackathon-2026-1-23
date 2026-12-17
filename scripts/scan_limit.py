"""How close can the SEM frame time get to the physical (shot-noise) limit?

Same set-up as scan_budget.py: real 1000x reference texture (owner data, numbers only), known warp (0.5 % strain +
2 % local bump), noise for N line averages sigma_N = sigma_40 * sqrt(40 / N) (ASSUMED independent per pass).
For each N we MEASURE the full-DIC error with
  base     : 31 px subsets (as everywhere else),
  smooth1  : Gaussian pre-filter sigma 1 px on both images (cheap denoising),
  subset51 : 51 px subsets (more pixels per point, coarser strain resolution),
and compute the per-subset lower bound for an unbiased estimator (noise in both images):
  var(u) >= (sigma_ref^2 + sigma_N^2) / sum(gx^2)   (same form for v with gy)
(Wang, Sutton et al., Exp. Mech. 49, 2009; Pan et al., Opt. Lasers Eng. 48, 2010). sum(g^2) is taken from the
reference itself, which contains its own noise, so the bound is slightly optimistic.
Frame time T_N = 30.4 min * N / 40 (ASSUMED proportional; one pass = 0.76 min).
Writes results/scan_limit.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.fields import FullDIC, Grid  # noqa: E402
from scan_budget import immerkaer  # noqa: E402

T40, N40 = 30.4, 40


def main():
    ref_full = np.load(ROOT / "data" / "real" / "sem1000x.npz")["ref"]
    sig40 = immerkaer(ref_full)
    ref = ref_full[100:1124, 200:1224].astype(float)
    n = ref.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(float) - n / 2

    def field(X, Y):
        g = np.exp(-(X ** 2 + Y ** 2) / (2 * 80.0 ** 2))
        return 0.005 * X + 0.02 * X * g, -0.0015 * Y
    X, Y = x.copy(), y.copy()
    for _ in range(10):
        u, v = field(X, Y); X, Y = x - u, y - v
    cur0 = ndimage.map_coordinates(ref, [Y + n / 2, X + n / 2], order=3, mode="reflect")
    gx = ndimage.sobel(ref, 1) / 8; gy = ndimage.sobel(ref, 0) / 8
    rows = []
    for M, tag in ((15, "base"), (15, "smooth1"), (25, "subset51")):
        g = Grid(H=n, W=n, step=16, margin=60)
        ut, vt = field(g.X - n / 2.0, g.Y - n / 2.0)
        box = 2 * M + 1
        sgx = ndimage.uniform_filter(gx ** 2, box) * box ** 2
        sgy = ndimage.uniform_filter(gy ** 2, box) * box ** 2
        sgx, sgy = sgx[g.Y, g.X], sgy[g.Y, g.X]
        rng = np.random.default_rng(0)
        refi = ref.astype(np.uint8)
        refp = ndimage.gaussian_filter(ref, 1.0) if tag == "smooth1" else ref
        dic = FullDIC(refp.astype(np.float32), g, M=M, warm=False, radius=6)
        for N in (40, 10, 5, 3, 2, 1):
            sN = sig40 * np.sqrt(N40 / N)
            extra = np.sqrt(max(sN ** 2 - sig40 ** 2, 0))
            errs = []
            for rep in range(2):
                cur = np.clip(cur0 + rng.normal(0, extra, cur0.shape), 0, 255).astype(np.uint8).astype(np.float32)
                if tag == "smooth1":
                    cur = ndimage.gaussian_filter(cur, 1.0)
                r = dic(cur)
                errs.append(np.sqrt(np.mean((r["U"] - ut) ** 2 + (r["V"] - vt) ** 2)))
            bound = float(np.sqrt(np.mean((sig40 ** 2 + sN ** 2) * (1 / sgx + 1 / sgy))))
            rows.append(dict(variant=tag, subset_px=box, N=N, frame_min=round(T40 * N / N40, 2),
                             sigma_grey=round(sN, 2), dic_rmse_px=round(float(np.mean(errs)), 4),
                             bound_px=round(bound, 4)))
            print(rows[-1], flush=True)
    del refi
    out = dict(sigma40=round(sig40, 2), one_pass_min=round(T40 / N40, 2), rows=rows,
               note="bound = per-subset lower bound for unbiased subset matching (no prior); MEASURED dic_rmse; "
                    "frame_min ASSUMED proportional to N")
    (ROOT / "results" / "scan_limit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
