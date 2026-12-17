"""Real pairs with the row-wise scan-distortion correction (dic.fields.scan_row_offsets).
python scripts/real_pairs_scan.py  -> results/real_pairs_scan.csv, figures/real_<pair>_scan.png
Stripe index = std over node rows of the row-mean of du/dy + dv/dy... here: of the row means of exy
(a row shift d(y) adds d'(y)/2 to exy and nothing to exx), in strain units. Agreement is with full DIC
after the same correction, on the best 90 % ZNCC nodes of full DIC."""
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
from dic.bench import load_cfg  # noqa: E402
from dic.fields import FullDIC, Grid, OpticalFlow, scan_row_offsets, strain_from_grid  # noqa: E402

PAIRS = {"sem1000x": 37.22e-3, "x2500": None}
STEP, M, MARGIN = 16, 20, 72


def correct(r):
    du, dv = scan_row_offsets(r["U"]), scan_row_offsets(r["V"])
    return r["U"] - du[:, None], r["V"] - dv[:, None], du, dv


def stripe(U, V, step):
    _, _, exy, _ = strain_from_grid(U, V, step)
    return float(np.nanstd(np.nanmean(exy, 1)))


def main():
    rows = []
    for name, px in PAIRS.items():
        d = np.load(ROOT / "data" / "real" / f"{name}.npz")
        ref, cur = d["ref"], d["cur"]
        H, W = ref.shape
        g = Grid(H=H, W=W, step=STEP, margin=MARGIN)
        res = {"full_dic": FullDIC(ref, g, M=M, warm=False, radius=12)(cur),
               "dis_flow": OpticalFlow(ref, g, "dis")(cur)}
        cal = load_cfg()
        cfg = AdaptiveConfig(M=M, M_small=12, flow="first", budget=0.10, radius=12,
                             sigma_scale=cal.sigma_scale, meas_sigma=cal.meas_sigma)
        res["gp_dic_flow"] = AdaptiveGPDIC(ref, g, cfg)(cur)
        F = res["full_dic"]
        good = F["zncc"] >= np.quantile(F["zncc"], 0.1)
        FU, FV, fdu, fdv = correct(F)
        for m, r in res.items():
            U, V, du, dv = correct(r)
            e0 = np.hypot(r["U"] - F["U"], r["V"] - F["V"])
            e1 = np.hypot(U - FU, V - FV)
            rows.append(dict(pair=name, method=m, ms=round(r["ms"], 1), frac_subsets=round(r["n_subsets"] / g.n, 3),
                             agree_px_raw=round(float(np.sqrt(np.mean(e0[good] ** 2))), 4),
                             agree_px_corrected=round(float(np.sqrt(np.mean(e1[good] ** 2))), 4),
                             stripe_exy_raw=round(stripe(r["U"], r["V"], g.step), 6),
                             stripe_exy_corrected=round(stripe(U, V, g.step), 6),
                             row_shift_rms_px=round(float(np.sqrt(np.mean(du ** 2 + dv ** 2))), 4)))
            print(rows[-1], flush=True)
        A = res["gp_dic_flow"]
        AU, AV, adu, adv = correct(A)
        ext = [g.xs[0], g.xs[-1], g.ys[-1], g.ys[0]]
        e_raw = strain_from_grid(F["U"], F["V"], g.step)[3]
        e_fc = strain_from_grid(FU, FV, g.step)[3]
        e_ac = strain_from_grid(AU, AV, g.step)[3]
        vmax = float(np.nanpercentile(e_raw, 98))
        fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
        ax[0, 0].imshow(ref, cmap="gray"); ax[0, 0].set_title("reference image")
        panels = ((ax[0, 1], e_raw, "full DIC, equivalent strain (raw)"),
                  (ax[0, 2], e_fc, "full DIC after row-shift correction"),
                  (ax[1, 0], e_ac, f"ours (GP-DIC, {A['n_subsets'] / g.n:.0%} subsets) after correction"))
        for a, e, t in panels:
            a.imshow(ref, cmap="gray", alpha=0.4, extent=[0, W, H, 0])
            im = a.imshow(e, extent=ext, vmin=0, vmax=vmax, cmap="viridis", alpha=0.85); a.set_title(t)
        fig.colorbar(im, ax=[ax[0, 1], ax[0, 2], ax[1, 0]], shrink=0.6, label="equivalent strain")
        ax[1, 1].imshow(ref, cmap="gray", alpha=0.4, extent=[0, W, H, 0])
        imc = ax[1, 1].imshow(A["conf"], extent=ext, vmin=0, vmax=1, cmap="magma", alpha=0.85)
        ax[1, 1].set_title("our confidence, P(|error| < 0.05 px)")
        fig.colorbar(imc, ax=ax[1, 1], shrink=0.6)
        ax[1, 2].plot(fdu, g.ys, label="u shift (full DIC)"); ax[1, 2].plot(fdv, g.ys, label="v shift (full DIC)")
        ax[1, 2].invert_yaxis(); ax[1, 2].set_xlabel("estimated row shift (px)"); ax[1, 2].set_ylabel("image row")
        ax[1, 2].legend(); ax[1, 2].set_title("scan distortion found per row")
        for a in ax.ravel()[:5]:
            a.set_xticks([]); a.set_yticks([])
        fig.savefig(ROOT / "figures" / f"real_{name}_scan.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    with open(ROOT / "results" / "real_pairs_scan.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
