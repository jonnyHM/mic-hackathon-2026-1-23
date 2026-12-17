"""Run all methods on the two real example pairs from the challenge owners (data/real/*.npz, made from the
uploaded TIF/BMP files: grey = cv2 BGR2GRAY; the SEM info bar below row 2050 is cut off).
No ground truth exists, so full DIC (cold start, the PDF's reference method) is the reference: we report each
method's agreement with full DIC on the 90 % of nodes where full DIC has the highest ZNCC, runtime, and subsets correlated.
Writes results/real_pairs.csv and figures/real_<pair>.png."""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.adaptive import AdaptiveConfig, AdaptiveGPDIC  # noqa: E402
from dic.fields import FullDIC, Grid, OpticalFlow, strain_from_grid  # noqa: E402

PAIRS = {"sem1000x": 37.22e-3, "x2500": None}  # um/px; 1000x from the TIFF metadata, 2500x BMP has none
STEP, M, MARGIN = 16, 20, 72


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    rows = []
    for name, px in PAIRS.items():
        d = np.load(ROOT / "data" / "real" / f"{name}.npz")
        ref, cur = d["ref"], d["cur"]
        H, W = ref.shape
        g = Grid(H=H, W=W, step=STEP, margin=MARGIN)
        res = {}
        full = FullDIC(ref, g, M=M, warm=False, radius=12)
        res["full_dic"] = full(cur)
        for k in ("dis", "farneback"):
            res[f"{k}_flow"] = OpticalFlow(ref, g, k)(cur)
        cfg = AdaptiveConfig(M=M, M_small=12, flow="first", budget=0.10, radius=12)
        res["gp_dic_flow"] = AdaptiveGPDIC(ref, g, cfg)(cur)
        F = res["full_dic"]
        good = F["zncc"] >= np.quantile(F["zncc"], 0.1)  # best 90 % of full-DIC nodes
        for m, r in res.items():
            e = np.hypot(r["U"] - F["U"], r["V"] - F["V"])
            _, _, _, eeq = strain_from_grid(r["U"], r["V"], g.step)
            _, _, _, eeqF = strain_from_grid(F["U"], F["V"], g.step)
            row = dict(pair=name, method=m, nodes=g.n, ms=round(r["ms"], 1), subsets=r["n_subsets"],
                       frac_subsets=round(r["n_subsets"] / g.n, 3),
                       agree_rmse_px=round(float(np.sqrt(np.mean(e[good] ** 2))), 4),
                       agree_median_px=round(float(np.median(e[good])), 4),
                       agree_eeq_rmse=round(float(np.sqrt(np.mean((eeq - eeqF)[good] ** 2))), 5),
                       full_good_frac=round(float(good.mean()), 3))
            rows.append(row)
            print(row, flush=True)
        # figure: reference, full-DIC eeq, hybrid eeq, hybrid measured nodes + confidence, ZNCC
        A = res["gp_dic_flow"]
        _, _, _, eF = strain_from_grid(F["U"], F["V"], g.step)
        _, _, _, eA = strain_from_grid(A["U"], A["V"], g.step)
        _, _, _, eD = strain_from_grid(res["dis_flow"]["U"], res["dis_flow"]["V"], g.step)
        ext = [g.xs[0], g.xs[-1], g.ys[-1], g.ys[0]]
        vmax = float(np.nanpercentile(eF, 98))
        fig, ax = plt.subplots(2, 3, figsize=(15, 8))
        ax[0, 0].imshow(ref, cmap="gray"); ax[0, 0].set_title("reference")
        ax[0, 1].imshow(cur, cmap="gray"); ax[0, 1].set_title("current")
        ax[0, 2].imshow(F["zncc"], extent=ext, vmin=0.8, vmax=1, cmap="magma"); ax[0, 2].set_title("full DIC ZNCC")
        for a, e, t in ((ax[1, 0], eF, f"full DIC eq. strain ({F['ms']:.0f} ms)"),
                        (ax[1, 1], eA, f"GP-DIC + flow ({A['ms']:.0f} ms, {A['n_subsets'] / g.n:.0%} subsets)"),
                        (ax[1, 2], eD, f"DIS flow ({res['dis_flow']['ms']:.0f} ms)")):
            a.imshow(ref, cmap="gray", alpha=0.5, extent=[0, W, H, 0])
            im = a.imshow(e, extent=ext, vmin=0, vmax=vmax, cmap="viridis", alpha=0.8)
            a.set_title(t)
        yy, xx = np.nonzero(A["measured"])
        ax[1, 1].scatter(g.xs[xx], g.ys[yy], s=1, c="w")
        fig.colorbar(im, ax=ax[1, :].tolist(), shrink=0.7, label="equivalent strain")
        for a in ax.ravel():
            a.set_xticks([]); a.set_yticks([])
        fig.savefig(ROOT / "figures" / f"real_{name}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)
    with open(ROOT / "results" / "real_pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
