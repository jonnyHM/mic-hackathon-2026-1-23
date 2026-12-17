"""Scan-order replay of 'scan less' on the owners' real 1000x SEM pair (numbers only; images never saved).

python scripts/scan_order_real.py N_LOW [N_LOW ...]  -> results/scan_order_real_N<N>.csv

The real current image (40 line averages, 30.4 min per frame, from the TIFF metadata) is re-acquired in a
simulation, row by row in raster order:
1. Fast pass, N_low averages per line. Noise: extra Gaussian noise so that sigma = sigma_40 * sqrt(40 / N_low)
   (sigma_40 = 4.47 grey levels, results/scan_budget.json; independent noise per pass is assumed).
   Line time: 30.4 min / (rows * 40). Row y of the fast pass is acquired at t = (y + 1) * N_low * t_line.
2. Scan distortion during the fast pass. The 40x frame shows a non-linear row shift d40(y) (MEASURED with
   dic.fields.scan_row_offsets on full DIC, 0.68 px rms). Assumed: it comes from a drift path g(t) in wall-clock
   time, d40(y) = g(30.4 min * y / H). The fast pass sees the same path over a shorter time:
   d_fast(y) = g(T_fast * y / H). The image rows are moved by d_fast(y) - d40(y).
3. Our method on the fast frame (GP-DIC) gives the uncertainty map. Nodes with confidence < 0.5
   or ZNCC in the lowest 10 % become up to 3 rectangles (2-node margin): the reduced rasters (RULE=absolute).
   RULE=relative: the 10 % of nodes with the largest predicted sigma + the lowest 10 % ZNCC.
4. Rescan: the rectangle rows are taken from the real 40x image, acquired after the fast pass. A linear drift at
   rate v (px/min, ASSUMED: 0 / 0.025 / 0.05 / 0.1) moves each rectangle by v * (t_rescan - t_fast(row)) in x and y
   relative to the fast-pass pixels around it (the stitching error), plus g(t) at the rescan time inside it.
   Variant 'registered': each box is aligned to the fast-pass pixels it replaces by one sub-pixel phase
   correlation shift (skimage.registration.phase_cross_correlation) before it is inserted.
5. Full DIC (same settings as scripts/real_pairs_scan.py) on the composite image; compared with full DIC on the
   real 40x image (reference), on the best 90 % ZNCC nodes, after the row-shift correction of both and after
   removing an affine fit of the difference (uniform drift is indistinguishable from rigid motion and uniform
   strain; reported apart).
Scan time = T_fast + area_rect * 30.4 min (time proportional to rows x averages; no settling time).
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.adaptive import AdaptiveConfig, AdaptiveGPDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.fields import FullDIC, Grid, scan_row_offsets, strain_from_grid  # noqa: E402

T40, N40, SIG40 = 30.4, 40, 4.47
STEP, M, MARGIN = 16, 20, 72
RATES = [0.0, 0.05, 0.1]
TOL = 0.05
RULE = __import__('os').environ.get('RULE', 'absolute')


def k_rects(mask, k=3, margin=2):
    lab, n = ndimage.label(ndimage.binary_dilation(mask, iterations=margin))
    sl = ndimage.find_objects(lab)
    order = np.argsort([-(lab[s] == i + 1).sum() for i, s in enumerate(sl)])[:k]
    cover = np.zeros(mask.shape, bool)
    for i in order:
        cover[sl[i]] = True
    return [sl[i] for i in order], cover


def rows_to_px(d_nodes, ys, H):
    return np.interp(np.arange(H), ys, d_nodes)


def shift_rows(img, dx, dy):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return ndimage.map_coordinates(img.astype(np.float32), [yy - dy[:, None], xx - dx[:, None]], order=3,
                                   mode="reflect")


def compare(r, F, good):
    def corr(U, V):
        return U - scan_row_offsets(U)[:, None], V - scan_row_offsets(V)[:, None]
    FU, FV = corr(F["U"], F["V"])
    U, V = corr(r["U"], r["V"])
    # An affine difference (translation, rotation, uniform strain) between the two acquisitions is what a uniform
    # drift rate produces; it cannot be told from specimen motion and our drift path g(t) is only known up to its
    # linear part, so it is removed here and reported apart (apparent strain = v * T_frame / H, DERIVED).
    Y, X = np.mgrid[0:U.shape[0], 0:U.shape[1]]
    A = np.stack([np.ones(good.sum()), X[good], Y[good]], 1)
    for P, Q in ((U, FU), (V, FV)):
        c, *_ = np.linalg.lstsq(A, (P - Q)[good], rcond=None)
        P -= c[0] + c[1] * X + c[2] * Y
    e = np.hypot(U - FU, V - FV)
    ex_f = strain_from_grid(FU, FV, STEP)[0]
    ex_r = strain_from_grid(U, V, STEP)[0]
    return (float(np.sqrt(np.mean(e[good] ** 2))), float(np.nanpercentile(e[good], 95)),
            float(np.sqrt(np.nanmean((ex_r - ex_f)[good] ** 2))) * 100, e)


def main():
    d = np.load(ROOT / "data" / "real" / "sem1000x.npz")
    ref, cur = d["ref"], d["cur"].astype(np.float32)
    H, W = ref.shape
    g = Grid(H=H, W=W, step=STEP, margin=MARGIN)
    full = FullDIC(ref, g, M=M, warm=False, radius=12)
    t0 = time.time()
    F = full(cur.astype(np.uint8))
    good = F["zncc"] >= np.quantile(F["zncc"], 0.1)
    du40 = rows_to_px(scan_row_offsets(F["U"]), g.ys, H)
    dv40 = rows_to_px(scan_row_offsets(F["V"]), g.ys, H)
    yfrac = np.arange(H) / (H - 1)
    print(f"reference full DIC {time.time() - t0:.0f} s, row shift rms {np.sqrt(np.mean(du40**2 + dv40**2)):.2f} px",
          flush=True)
    cal = load_cfg()
    cfg = AdaptiveConfig(M=M, M_small=12, flow="first", budget=0.10, radius=12,
                         sigma_scale=cal.sigma_scale, meas_sigma=cal.meas_sigma)
    t_line = T40 / (H * N40)
    rows = []
    for n_low in [int(a) for a in sys.argv[1:]] or [2, 3, 5, 10]:
        rng = np.random.default_rng(n_low)
        T_fast = H * n_low * t_line
        # fast pass: compressed drift path + extra noise
        gu = lambda frac: np.interp(frac, yfrac, du40)  # noqa: E731  g(t) with t as fraction of 30.4 min
        gv = lambda frac: np.interp(frac, yfrac, dv40)  # noqa: E731
        s = T_fast / T40
        fast = shift_rows(cur, gu(yfrac * s) - du40, gv(yfrac * s) - dv40)
        sig_extra = SIG40 * np.sqrt(max(N40 / n_low - 1, 0))
        fast = fast + rng.normal(0, sig_extra, fast.shape).astype(np.float32)
        fast_u8 = np.clip(np.round(fast), 0, 255).astype(np.uint8)
        A = AdaptiveGPDIC(ref, g, cfg)(fast_u8)
        flag = (A["conf"] < 0.5) | (A["zncc"] < np.quantile(A["zncc"], 0.1))
        if RULE == "relative":  # the 10 % least certain nodes (largest predicted sigma) + lowest 10 % ZNCC
            flag = (A["sigma"] >= np.quantile(A["sigma"], 0.9)) | (A["zncc"] < np.quantile(A["zncc"], 0.1))
        rects, cover = k_rects(flag)
        # node rectangles -> pixel rows/cols (half a step margin)
        px_rects = []
        for sl in rects:
            y0 = max(int(g.ys[sl[0].start] - STEP // 2), 0); y1 = min(int(g.ys[sl[0].stop - 1] + STEP // 2), H)
            x0 = max(int(g.xs[sl[1].start] - STEP // 2), 0); x1 = min(int(g.xs[sl[1].stop - 1] + STEP // 2), W)
            px_rects.append((y0, y1, x0, x1))
        mask_px = np.zeros((H, W), bool)
        for y0, y1, x0, x1 in px_rects:
            mask_px[y0:y1, x0:x1] = True
        area = float(mask_px.mean())
        # rescan time: each rectangle at 40x, rows proportional to its area share of a full frame
        T_scan = T_fast + area * T40
        r_fast = compare(full(fast_u8), F, good)
        base = dict(n_low=n_low, fast_min=round(T_fast, 2), rect_area=round(area, 3), n_rects=len(px_rects),
                    flagged_nodes=round(float(flag.mean()), 3), scan_min=round(T_scan, 2),
                    saved=round(1 - T_scan / T40, 3))
        rows.append(dict(base, policy="fast_only", drift_px_per_min=np.nan, scan_min=round(T_fast, 2),
                         saved=round(1 - T_fast / T40, 3), rmse_px=round(r_fast[0], 4), p95_px=round(r_fast[1], 4),
                         exx_rmse_pp=round(r_fast[2], 4),
                         rmse_in_rects_px=round(float(np.sqrt(np.mean(r_fast[3][good & cover] ** 2))), 4)
                         if (good & cover).any() else np.nan))
        print(rows[-1], flush=True)
        for v, reg in [(v, r) for v in RATES for r in (False, True)]:
            comp = fast.copy()
            t_cursor = T_fast
            for y0, y1, x0, x1 in px_rects:
                h = y1 - y0
                frac_w = (x1 - x0) / W
                t_rows = t_cursor + (np.arange(h) + 1) * N40 * t_line * frac_w  # reduced raster: shorter lines
                t_fast_rows = (np.arange(y0, y1) + 1) * n_low * t_line
                off = v * (t_rows - t_fast_rows)  # linear drift between fast pass and rescan, px
                gux = gu(np.clip(t_rows / T40, 0, 1)) - du40[y0:y1]
                gvy = gv(np.clip(t_rows / T40, 0, 1)) - dv40[y0:y1]
                dx = np.zeros(H, np.float32); dy = np.zeros(H, np.float32)
                dx[y0:y1] = off + gux; dy[y0:y1] = off + gvy
                patch = shift_rows(cur[:, :], dx, dy)[y0:y1, x0:x1]
                if reg:  # register the box to the fast-pass pixels it replaces (one sub-pixel shift per box)
                    sh, _, _ = phase_cross_correlation(fast[y0:y1, x0:x1], patch, upsample_factor=20)
                    patch = ndimage.shift(patch, sh, order=3, mode="nearest")
                comp[y0:y1, x0:x1] = patch
                t_cursor = t_rows[-1]
            comp_u8 = np.clip(np.round(comp), 0, 255).astype(np.uint8)
            r = compare(full(comp_u8), F, good)
            rows.append(dict(base, policy="fast_plus_rects_registered" if reg else "fast_plus_rects", drift_px_per_min=v, scan_min=round(t_cursor, 2),
                             saved=round(1 - t_cursor / T40, 3), rmse_px=round(r[0], 4), p95_px=round(r[1], 4),
                             exx_rmse_pp=round(r[2], 4),
                             rmse_in_rects_px=round(float(np.sqrt(np.mean(r[3][good & cover] ** 2))), 4)
                             if (good & cover).any() else np.nan))
            print(rows[-1], flush=True)
        tag = ("_".join(sys.argv[1:]) or "all") + ("_rel" if RULE == "relative" else "")
        with open(ROOT / "results" / f"scan_order_real_N{tag}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
