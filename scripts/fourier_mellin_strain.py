"""Fourier idea, tested: local strain directly from spectra, without differentiating u, v.

Per node: window (2h x 2h, Hann) of log(I0) and log(In) (log makes a multiplicative illumination change
additive, i.e. a DC term), FFT magnitude (shift invariant), log-polar resampling (cv2.warpPolar), phase
correlation of the two log-polar magnitudes: the radial shift gives the isotropic scale change
(dilatation (exx + eyy) / 2 for small strain; the spectrum shrinks when the image stretches), the angular
shift the rotation. Compared with the dilatation from full DIC displacements (plane fit, same as all
methods) against the analytic truth on a held-out test case.
python scripts/fourier_mellin_strain.py [case] [h]   -> results/fourier_mellin.json"""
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


def fm_dilatation(I0, In, centres, h=32, R=128):
    win = cv2.createHanningWindow((2 * h, 2 * h), cv2.CV_32F)
    lp_win = cv2.createHanningWindow((R, R), cv2.CV_32F)
    a0 = np.pad(np.log1p(I0.astype(np.float32)), h, mode="reflect")
    a1 = np.pad(np.log1p(In.astype(np.float32)), h, mode="reflect")
    centres = centres + h
    out = np.zeros(len(centres)); rot = np.zeros(len(centres))
    M = R / np.log(h)  # log-polar: radius index = M * ln(r)
    for i, (x, y) in enumerate(centres):
        mags = []
        for a in (a0, a1):
            w = a[y - h:y + h, x - h:x + h]
            w = (w - w.mean()) * win
            F = np.fft.fftshift(np.abs(np.fft.fft2(w))).astype(np.float32)
            F = np.log1p(F)
            lp = cv2.warpPolar(F, (R, R), (h, h), h, cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR)
            mags.append(lp)
        (dr, dth), _ = cv2.phaseCorrelate(mags[0].astype(np.float64), mags[1].astype(np.float64), lp_win.astype(np.float64))
        # spectrum scale s_f = exp(dr / (R / ln h)); image scale = 1 / s_f
        out[i] = np.exp(-dr * np.log(h) / R) - 1
        rot[i] = dth * 360 / R
    return out, rot


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "T02_band"
    h = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    frames, p = load_case(ROOT / "data" / "testset", case)
    g = Grid()
    dic = FullDIC(frames[0], g, warm=True)
    res = dict(case=case, half_window=h, frames=[])
    for n in range(1, len(frames)):
        r = dic(frames[n])
        if n % 5:
            continue
        exx, eyy, _, _ = strain_from_grid(r["U"], r["V"], g.step)
        tx, ty, _ = gt_strain(g.X.astype(float), g.Y.astype(float), n, p)
        dil_t = (tx + ty) / 2
        t0 = time.perf_counter()
        fm, _ = fm_dilatation(frames[0], frames[n], g.centres, h)
        ms = (time.perf_counter() - t0) * 1e3
        fm = fm.reshape(g.shape)
        row = dict(frame=n, dic_dil_rmse=float(np.sqrt(np.mean(((exx + eyy) / 2 - dil_t) ** 2))),
                   fm_dil_rmse=float(np.sqrt(np.mean((fm - dil_t) ** 2))), fm_ms=round(ms),
                   true_dil_range=[float(dil_t.min()), float(dil_t.max())])
        res["frames"].append(row); print(row, flush=True)
    (ROOT / "results" / "fourier_mellin.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
