"""Real optical (camera) images with known truth: 11 stationary images of a speckled tensile specimen, camera 0 of
'Set 3' in Zenodo record 13375616 (Experimental dataset: stationary images for DIC uncertainty quantification,
CC BY 4.0). The specimen does not move, so the true displacement change and the true strain are zero; what remains
is the measurement error, evaluated on the speckled specimen (mask from local contrast) (image noise, plus any small vibration of the whole scene, reported apart as the mean
shift). Images are git-ignored (data/real/stationary/); fetch them with scripts/download_stationary.py.

python scripts/run_stationary.py -> results/stationary_optical.csv
Reference = first image; each later image is measured against it, as a sequence, by
classical DIC (IC-GN on every node, warm-started) and ours (GP-DIC, flow prior, raw-flow start).
"""
import csv
import glob
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.adaptive import AdaptiveGPDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.fields import FullDIC, Grid, strain_from_grid  # noqa: E402

STEP, M = 16, 15


def to_u8(a, lo, hi):
    return np.clip((a.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def main():
    files = sorted(glob.glob(str(ROOT / "data" / "real" / "stationary" / "*_0.tiff")))
    imgs = [np.array(Image.open(f)) for f in files]
    lo, hi = np.percentile(imgs[0], [0.5, 99.5])
    imgs = [to_u8(a, lo, hi) for a in imgs]
    # specimen mask: the dark background has no speckle; keep pixels whose local std (31 px window) exceeds 15
    # grey levels, eroded by one subset so that no subset reaches the edge; crop to the specimen columns
    import cv2
    from scipy import ndimage
    f = imgs[0].astype(np.float32)
    k = (31, 31)
    sd = np.sqrt(np.clip(cv2.blur(f * f, k) - cv2.blur(f, k) ** 2, 0, None))
    mask = ndimage.binary_erosion(sd > 15, iterations=M + 2)
    cols = np.where(mask.any(0))[0]
    x0, x1 = max(cols[0] - 64, 0), min(cols[-1] + 64, mask.shape[1])
    imgs = [a[:, x0:x1].copy() for a in imgs]; mask = mask[:, x0:x1]
    H, W = imgs[0].shape
    g = Grid(H=H, W=W, step=STEP, margin=64)
    roi = mask[g.Y, g.X]
    full = FullDIC(imgs[0], g, M=M, warm=True, radius=8)
    ours = AdaptiveGPDIC(imgs[0], g, load_cfg(M=M, flow="always", flow_prior=True, raw_start=True), roi=roi)
    rows = []
    for n in range(1, len(imgs)):
        for name, m in (("classical", full), ("ours", ours)):
            r = m(imgs[n])
            U, V = r["U"], r["V"]
            ok = np.isfinite(U) & np.isfinite(V) & roi
            mu, mv = float(np.mean(U[ok])), float(np.mean(V[ok]))
            exx, eyy, exy, _ = strain_from_grid(U, V, STEP)
            exx, eyy, exy = (np.where(ndimage.binary_erosion(roi), a, np.nan) for a in (exx, eyy, exy))
            rows.append(dict(image=n, method=name, ms=round(r["ms"], 1),
                             frac_subsets=round(float(np.mean(r["measured"][roi])) if name == "ours" else 1.0, 3),
                             nodes=int(ok.sum()),
                             rms_disp_px=round(float(np.sqrt(np.mean(U[ok] ** 2 + V[ok] ** 2))), 4),
                             mean_shift_px=round(float(np.hypot(mu, mv)), 4),
                             rms_disp_minus_mean_px=round(float(np.sqrt(np.mean((U[ok] - mu) ** 2 + (V[ok] - mv) ** 2))), 4),
                             rms_strain_pct=round(float(np.sqrt(np.nanmean(exx ** 2 + eyy ** 2 + 2 * exy ** 2))) * 100, 4)))
            print(rows[-1], flush=True)
    with open(ROOT / "results" / "stationary_optical.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
