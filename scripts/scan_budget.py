"""'Scan less' estimate: how much SEM frame time could the uncertainty map save?

1. Noise of the real 1000x SEM reference (40x line averaging, from the TIFF metadata) by Immerkaer's
   Laplacian estimator (an upper bound: fine texture also counts as noise).
2. Noise for N averaged lines: sigma_N = sigma_40 * sqrt(40 / N) (independent noise per pass; ASSUMED).
3. DIC error vs N, MEASURED by simulation: the real reference texture (1024 x 1024 crop away from the
   notch) warped by a known field (0.5 % uniform strain + a 2 % local bump), extra Gaussian noise added to
   the current image to reach sigma_N, full DIC (31 px subsets, 16 px step), RMSE vs the known field.
4. Frame time for N averages: T_N = 30.4 min * N / 40 (ASSUMED proportional; 30.4 min and 40 averages are
   from the metadata). Policy: one fast pass with N_low everywhere + a reduced-raster rescan at 40x of the
   area fraction f that the uncertainty map flags. f is MEASURED on the demo sequence (share of nodes that
   are critical, moving, warned or flagged per frame).
Writes results/scan_budget.json and figures/scan_budget.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.fields import FullDIC, Grid  # noqa: E402

T40_MIN, N40 = 30.4, 40


def immerkaer(img):
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    c = ndimage.convolve(img.astype(float), k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(c).mean() / 6)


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
    g = Grid(H=n, W=n, step=16, margin=48)
    ut, vt = field(g.X - n / 2.0, g.Y - n / 2.0)
    rng = np.random.default_rng(0)
    rows = []
    for N in (40, 20, 10, 5, 3, 2, 1):
        sN = sig40 * np.sqrt(N40 / N)
        extra = np.sqrt(max(sN ** 2 - sig40 ** 2, 0))
        errs = []
        for rep in range(2):
            cur = np.clip(cur0 + rng.normal(0, extra, cur0.shape), 0, 255).astype(np.uint8)
            r = FullDIC(ref.astype(np.uint8), g, M=15, warm=False, radius=6)(cur)
            errs.append(np.sqrt(np.mean((r["U"] - ut) ** 2 + (r["V"] - vt) ** 2)))
        rows.append(dict(N=N, sigma=round(sN, 2), frame_min=round(T40_MIN * N / N40, 2),
                         dic_rmse_px=round(float(np.mean(errs)), 4)))
        print(rows[-1], flush=True)
    # area fraction the uncertainty map flags (demo sequence, from demo/data.json stage codes)
    fr = []
    dd = ROOT / "demo" / "data.json"
    if dd.exists():
        import base64
        D = json.loads(dd.read_text())
        for f in D["frames"][1:]:
            st = np.frombuffer(base64.b64decode(f["stage"]), np.uint8)
            fr.append(float(np.mean((st == 9) | (st == 1)) - 1 / 16))  # stage 1 minus the fixed lattice
    f_mean = float(np.mean(fr)) if fr else 0.25
    f_max = float(np.max(fr)) if fr else 0.25
    tol = 0.05  # px, upper end of classical DIC accuracy in the task PDF (Appendix.3)
    ok = [r for r in rows if r["dic_rmse_px"] <= tol]
    nlow = min(r["N"] for r in ok) if ok else 40
    t_policy = T40_MIN * (nlow / N40 + f_mean)
    out = dict(sigma40=round(sig40, 2), rows=rows, tol_px=tol, N_low=nlow, flagged_frac_mean=round(f_mean, 3),
               flagged_frac_max=round(f_max, 3), frame_min_full=T40_MIN, frame_min_policy=round(t_policy, 2),
               saving=round(1 - t_policy / T40_MIN, 3))
    (ROOT / "results" / "scan_budget.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["frame_min"] for r in rows], [r["dic_rmse_px"] for r in rows], "o-", color="#1c2f6e")
    for r in rows:
        ax.annotate(f"{r['N']}x", (r["frame_min"], r["dic_rmse_px"]), textcoords="offset points", xytext=(5, 5))
    ax.axhline(tol, ls="--", color="#e3120b"); ax.set_xlabel("frame time (min, ASSUMED proportional to averages)")
    ax.set_ylabel("DIC displacement RMSE (px, MEASURED)"); ax.set_title("SEM line averaging vs DIC error, real 1000x texture")
    fig.savefig(ROOT / "figures" / "scan_budget.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
