"""Stress test on REAL SEM textures with exact ground truth.
A 560 x 560 crop of a real SEM image is used as the material texture; dic.realistic.render deforms it with the
known displacement model (uniform tension, band, crack) plus SEM problems (row-wise scan distortion, drift,
noise, brightness drift). Ground truth is analytic, so every method is scored exactly.

python scripts/stress_real.py [methods] [tag]  -> results/stress_real_summary{tag}.csv (numbers only)

The images are private / owner data: they are read from git-ignored data/real/, and NO image, crop or figure
is written. Held-out images (never in network training): image3 and the very-border 10kx image. 'seen' images
were in the training textures of the _semlike network, so they flag optimism.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.bench import run  # noqa: E402
from dic.fields import Grid  # noqa: E402
from dic.realistic import render  # noqa: E402
from dic.synth import SeqParams, load_of  # noqa: E402

J = ROOT / "data" / "real" / "jonathan"
IMAGES = {  # name: (loader, status)
    "jon_image3": (lambda: np.asarray(Image.open(J / "6c336c21-image3.tif").convert("L")), "held-out"),
    "jon_very_border_10kx": (lambda: np.asarray(Image.open(J / "BR260520_01-T5_very-border-10kx_010.jpg").convert("L")), "held-out"),
    "jon_image1": (lambda: np.asarray(Image.open(J / "8cda6dcd-image1.tif").convert("L")), "seen"),
    "saarland_1000x_ref": (lambda: np.load(ROOT / "data" / "real" / "sem1000x.npz")["ref"], "seen"),
}
H = W = 512
S = 2
PAD = 24 * S
COND = {
    "mild": dict(DRIFT_STEP=0.5, scan_wave=0.0, scan_jitter=0.0, noise_grey=3.0, gain_drift=0.0, offset_drift=0.0),
    "sem_problems": dict(DRIFT_STEP=2.0, scan_wave=0.4, scan_jitter=0.15, noise_grey=12.0, gain_drift=0.15,
                         offset_drift=0.05),
}


def crop_texture(img):
    n = H + 2 * PAD // S
    y0 = int(0.1 * img.shape[0]); x0 = (img.shape[1] - n) // 2
    c = img[y0:y0 + n, x0:x0 + n].astype(np.float32)
    q = np.quantile(c, np.linspace(0, 1, 256))
    tex = ndimage.zoom(c, S, order=3)
    return (tex - tex.mean()) / tex.std(), q


def make_seq(img, cond, seed):
    c = dict(COND[cond]); ng = c.pop("noise_grey")
    p = SeqParams(H=H, W=W, n_frames=11, seed=seed, noise=0.0, **c)
    tex, q = crop_texture(img)
    rng = np.random.default_rng(seed + 1)
    frames, lut = [], None
    for n in range(p.n_frames):
        f = render(tex, PAD, n, p, S)
        if lut is None:
            lut = np.quantile(f, np.linspace(0, 1, 256))
        g = np.interp(f, lut, q)
        t = load_of(n, p)
        g = g * (1 + p.gain_drift * t) + 255 * p.offset_drift * t + rng.normal(0, ng, g.shape)
        frames.append(np.clip(np.round(g), 0, 255).astype(np.uint8))
    return np.stack(frames), p


if __name__ == "__main__":
    methods = (sys.argv[1] if len(sys.argv) > 1 else
               "full_dic_warm_scan,gp_dic_flowprior_scan,ai_dic_scan").split(",")
    TAG = sys.argv[2] if len(sys.argv) > 2 else ""
    g = Grid(H=H, W=W, step=16, margin=48)
    summ = []
    for k, (name, (load, status)) in enumerate(IMAGES.items()):
        img = load()
        for cond in COND:
            frames, p = make_seq(img, cond, 700 + 10 * k + (cond == "sem_problems"))
            for m in methods:
                rr = run(m, frames, p, g)
                s = dict(image=name, status=status, condition=cond, method=m)
                for col in ("ms", "frac_subsets", "disp_rmse_all", "disp_rmse_smooth", "disp_rmse_band",
                            "disp_rmse_crack", "eeq_rmse_all", "cover90"):
                    v = np.array([r.get(col, np.nan) for r in rr], float)
                    s[col] = round(float(np.nanmean(v)), 5) if np.isfinite(v).any() else ""
                summ.append(s); print(s, flush=True)
                with open(ROOT / "results" / f"stress_real_summary{TAG}.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, list(summ[0])); w.writeheader(); w.writerows(summ)
