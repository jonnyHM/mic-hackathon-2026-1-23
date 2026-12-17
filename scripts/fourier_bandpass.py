"""Refinement of the Fourier-log idea: remove the low-frequency content (background, illumination)
and keep the mid-frequency ring of the spectrum before the log-polar step; plus the usual high-pass emphasis
filter (Reddy & Chatterji 1996) and a finer log-polar grid. Same protocol as fourier_mellin_strain.py
(T02_band, frames 5..30 step 5, dilatation RMSE vs analytic truth, DIC dilatation as reference).
python scripts/fourier_bandpass.py -> results/fourier_bandpass.json"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dic.fields import FullDIC, Grid, strain_from_grid  # noqa: E402
from dic.synth import gt_strain  # noqa: E402
from score_testset import load_case  # noqa: E402


def fm(I0, In, centres, h=32, R=128, ring=None, emph=False):
    win = cv2.createHanningWindow((2 * h, 2 * h), cv2.CV_32F)
    lp_win = cv2.createHanningWindow((R, R), cv2.CV_64F)
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(2 * h)), np.fft.fftshift(np.fft.fftfreq(2 * h)), indexing="ij")
    rad = np.hypot(fx, fy) / 0.5  # 0 at DC, 1 at Nyquist
    filt = np.ones_like(rad)
    if ring is not None:  # radial ring: smooth band-pass (difference of Gaussians in frequency)
        lo, hi = ring
        filt *= (1 - np.exp(-(rad / lo) ** 2)) * np.exp(-(rad / hi) ** 2)
    if emph:  # Reddy & Chatterji high-pass emphasis
        X = np.cos(np.pi * fx) * np.cos(np.pi * fy)
        filt *= (1 - X) * (2 - X)
    a0 = np.pad(np.log1p(I0.astype(np.float32)), h, mode="reflect")
    a1 = np.pad(np.log1p(In.astype(np.float32)), h, mode="reflect")
    out = np.zeros(len(centres))
    for i, (x, y) in enumerate(centres + h):
        mags = []
        for a in (a0, a1):
            w = a[y - h:y + h, x - h:x + h]; w = (w - w.mean()) * win
            F = np.fft.fftshift(np.abs(np.fft.fft2(w))) * filt
            F = np.log1p(F).astype(np.float32)
            mags.append(cv2.warpPolar(F, (R, R), (h, h), h, cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR).astype(np.float64))
        (dr, _), _ = cv2.phaseCorrelate(mags[0], mags[1], lp_win)
        out[i] = np.exp(-dr * np.log(h) / R) - 1
    return out


VARIANTS = {"original (R 128)": dict(), "ring 0.1-0.6": dict(ring=(0.1, 0.6)), "R&C emphasis": dict(emph=True),
            "fine grid R 512": dict(R=512), "ring + fine grid": dict(ring=(0.1, 0.6), R=512),
            "ring + emphasis + fine grid": dict(ring=(0.1, 0.6), emph=True, R=512)}


def main():
    frames, p = load_case(ROOT / "data" / "testset", "T02_band")
    g = Grid(); dic = FullDIC(frames[0], g, warm=True)
    rows = []
    sub = np.arange(g.n)[::3]  # every 3rd node to keep the R 512 variants affordable
    for n in range(1, len(frames)):
        r = dic(frames[n])
        if n % 5:
            continue
        exx, eyy, _, _ = strain_from_grid(r["U"], r["V"], g.step)
        tx, ty, _ = gt_strain(g.X.astype(float), g.Y.astype(float), n, p)
        dt = ((tx + ty) / 2).ravel()[sub]
        row = dict(frame=n, dic=float(np.sqrt(np.mean(((exx + eyy) / 2).ravel()[sub] - dt) ** 2)) if False else
                   float(np.sqrt(np.mean((((exx + eyy) / 2).ravel()[sub] - dt) ** 2))))
        for name, kw in VARIANTS.items():
            t0 = time.perf_counter()
            d = fm(frames[0], frames[n], g.centres[sub], **kw)
            row[name] = float(np.sqrt(np.mean((d - dt) ** 2)))
            row[name + " ms/node"] = (time.perf_counter() - t0) * 1e3 / len(sub)
        rows.append(row); print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    (ROOT / "results" / "fourier_bandpass.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
