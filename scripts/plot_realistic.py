"""Side-by-side: real example images vs the SEM-like synthetic ones (crops, histograms, radial spectra).
python scripts/plot_realistic.py -> figures/realistic_vs_real.png (shows owner images: keep local)
and figures/realistic_synthetic_only.png (synthetic only, shareable)."""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def radial(img, n=1024):
    H, W = img.shape
    c = img[H // 2 - n // 2:H // 2 + n // 2, W // 2 - n // 2:W // 2 + n // 2].astype(float)
    c = (c - c.mean()) * np.outer(np.hanning(n), np.hanning(n))
    P = np.fft.fftshift(np.abs(np.fft.fft2(c)) ** 2)
    y, x = np.indices(P.shape); r = np.hypot(x - n // 2, y - n // 2).astype(int)
    prof = np.bincount(r.ravel(), P.ravel()) / np.bincount(r.ravel())
    return np.arange(n // 2) / n, prof[:n // 2] / prof[1:n // 2].sum()


pairs = [("sem1000x", 244, "sem1000x_like", "1000x"), ("x2500", 0, "x2500_like", "2500x")]
fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))
fig2, ax2 = plt.subplots(2, 2, figsize=(10, 9.5))
for i, (real, crop, syn, lab) in enumerate(pairs):
    r = np.load(ROOT / "data" / "real" / f"{real}.npz")["ref"]
    r = r[:-crop] if crop else r
    s = np.load(ROOT / "data" / "realistic" / f"{syn}.npz")["frames"]
    H, W = r.shape
    cr = (slice(H // 2 - 256, H // 2 + 256), slice(W // 2 - 256, W // 2 + 256))
    ax[i, 0].imshow(r[cr], cmap="gray", vmin=0, vmax=255); ax[i, 0].set_title(f"real {lab} reference (512 px crop)")
    ax[i, 1].imshow(s[0][cr], cmap="gray", vmin=0, vmax=255); ax[i, 1].set_title(f"synthetic {lab}-like, frame 0")
    ax[i, 2].hist(r.ravel(), 128, density=True, alpha=0.6, label="real", color="#1c2f6e")
    ax[i, 2].hist(s[0].ravel(), 128, density=True, alpha=0.6, label="synthetic", color="#e3120b")
    ax[i, 2].set_title("grey-level histogram"); ax[i, 2].legend()
    f, pr = radial(r); f2, ps = radial(s[0])
    ax[i, 3].loglog(f[1:], pr[1:], label="real", color="#1c2f6e"); ax[i, 3].loglog(f2[1:], ps[1:], label="synthetic", color="#e3120b")
    ax[i, 3].set_xlabel("spatial frequency (cycles / px)"); ax[i, 3].set_title("radial power spectrum"); ax[i, 3].legend()
    ax2[i, 0].imshow(s[0][cr], cmap="gray", vmin=0, vmax=255); ax2[i, 0].set_title(f"synthetic {lab}-like, reference")
    ax2[i, 1].imshow(s[-1][cr], cmap="gray", vmin=0, vmax=255); ax2[i, 1].set_title(f"synthetic {lab}-like, last load step")
for a in list(ax[:, :2].ravel()) + list(ax2.ravel()):
    a.set_xticks([]); a.set_yticks([])
fig.savefig(ROOT / "figures" / "realistic_vs_real.png", dpi=80, bbox_inches="tight")
fig2.savefig(ROOT / "figures" / "realistic_synthetic_only.png", dpi=90, bbox_inches="tight")
print("ok")
