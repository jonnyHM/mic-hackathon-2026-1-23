"""Why does the 2500x pair correlate poorly? Evidence for imaging vs surface change.
python scripts/diagnose_x2500.py -> results/x2500_diagnosis.json, figures/x2500_diagnosis.png"""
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
from dic.fields import FullDIC, Grid, strain_from_grid  # noqa: E402


def stats(img):
    f = img.astype(float)
    lap = ndimage.laplace(f)
    hp = f - ndimage.gaussian_filter(f, 1.0)
    # noise: robust sigma of the difference of horizontally adjacent pixels / sqrt(2) (includes fine texture)
    dn = np.median(np.abs(np.diff(f, axis=1))) * 1.4826 / np.sqrt(2)
    # correlation length: half-width at 1/e of the autocorrelation of the central 1024 px crop
    c = f[f.shape[0] // 2 - 512:f.shape[0] // 2 + 512, f.shape[1] // 2 - 512:f.shape[1] // 2 + 512]
    c = c - c.mean(); F = np.fft.fft2(c); ac = np.fft.fftshift(np.real(np.fft.ifft2(F * np.conj(F)))); ac /= ac.max()
    row = ac[512, 512:]; col = ac[512:, 512]
    lx = int(np.argmax(row < 1 / np.e)); ly = int(np.argmax(col < 1 / np.e))
    return dict(mean=float(f.mean()), std=float(f.std()), sharpness_lap_var=float(lap.var()),
                highpass_std=float(hp.std()), pixel_noise_est=float(dn), corr_len_x_px=lx, corr_len_y_px=ly,
                saturated_frac=float(np.mean((img <= img.min()) | (img >= img.max()))))


out = {}
for name in ("sem1000x", "x2500"):
    d = np.load(ROOT / "data" / "real" / f"{name}.npz")
    ref, cur = d["ref"], d["cur"]
    out[name] = dict(ref=stats(ref), cur=stats(cur))
    H, W = ref.shape
    g = Grid(H=H, W=W, step=16, margin=72)
    F = FullDIC(ref, g, M=20, warm=False, radius=12)(cur)
    _, _, _, eeq = strain_from_grid(F["U"], F["V"], g.step)
    z = F["zncc"]
    lo = eeq <= np.nanpercentile(eeq, 50); hi = eeq >= np.nanpercentile(eeq, 90)
    out[name]["zncc"] = dict(median=float(np.nanmedian(z)), p10=float(np.nanpercentile(z, 10)),
                             p90=float(np.nanpercentile(z, 90)),
                             median_low_strain_half=float(np.nanmedian(z[lo])),
                             median_top10_strain=float(np.nanmedian(z[hi])),
                             corr_zncc_vs_strain=float(np.corrcoef(np.nan_to_num(z[np.isfinite(eeq)]),
                                                                   eeq[np.isfinite(eeq)])[0, 1]))
    # ZNCC of the same subsets when the reference is compared with a slightly blurred copy of itself
    # (sigma 1 px): how much a focus change alone would cost
    out[name]["zncc_ref_vs_blurred_ref"] = float(np.nanmedian(
        FullDIC(ref, g, M=20, warm=False, radius=4)(ndimage.gaussian_filter(ref.astype(float), 1.0).astype(ref.dtype))["zncc"]))
    if name == "x2500":
        fig, ax = plt.subplots(1, 4, figsize=(20, 5))
        ax[0].imshow(ref, cmap="gray"); ax[0].set_title("reference 2500x")
        ax[1].imshow(cur, cmap="gray"); ax[1].set_title("current 2500x")
        ext = [g.xs[0], g.xs[-1], g.ys[-1], g.ys[0]]
        im = ax[2].imshow(z, extent=ext, cmap="magma", vmin=0.3, vmax=1); ax[2].set_title("ZNCC after best warp")
        fig.colorbar(im, ax=ax[2], shrink=0.7)
        im = ax[3].imshow(eeq, extent=ext, cmap="viridis", vmin=0, vmax=np.nanpercentile(eeq, 98))
        ax[3].set_title("equivalent strain (full DIC)"); fig.colorbar(im, ax=ax[3], shrink=0.7)
        for a in ax: a.set_xticks([]); a.set_yticks([])
        fig.savefig(ROOT / "figures" / "x2500_diagnosis.png", dpi=90, bbox_inches="tight")
(ROOT / "results" / "x2500_diagnosis.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
