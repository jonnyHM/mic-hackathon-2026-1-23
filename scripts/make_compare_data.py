"""Data for the side-by-side page (demo_compare/): classical full DIC vs our method on six scenarios.
python scripts/make_compare_data.py [--only scan] -> demo_compare/data.json (--only rebuilds one scenario in place)
Classical = subset DIC (31 px subsets, ZNCC + IC-GN) on every node, each frame started from the previous result;
in the scan-distortion scenario it gets the same row-wise scan correction as ours (dic.fields.ScanCorrected).
Ours = dic.api.LiveDIC (GP-DIC with optical-flow start, scan-row correction, confidence, early warning).
Scenarios are held-out test cases (seeds 100+) plus one 'few large load steps' sequence (seed 400).
Everything on the page is MEASURED from this run."""
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dic.api import LiveDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.fields import FullDIC, Grid, ScanCorrected, equivalent_strain, strain_from_grid  # noqa: E402
from dic.synth import SeqParams, displacement, gt_strain, load_of, make_sequence, near_crack  # noqa: E402
from score_testset import load_case  # noqa: E402

EMAX = 0.06
SCEN = [
    ("smooth", "T01_uniform", "Smooth stretching", "Uniform 1 % tension. Both should be easy."),
    ("band", "T02_band", "Shear band", "A narrow inclined band takes 8 % extra strain: the place where the specimen starts to neck."),
    ("crack", "T13_precursor_crack", "Crack with warning signs", "Strain concentrates at the edge before a crack opens at load step 19."),
    ("noise", "T05_noise_high", "Noisy images", "Three times more image noise (a fast or low-dose scan)."),
    ("scan", "T08_sem_drift_scan", "SEM scan distortion", "Beam drift during the 30-minute raster shifts whole image rows."),
    ("steps", None, "Few large load steps", "Only 6 images over the test (each SEM image takes 30 min): points jump several pixels."),
]


def q(a, hi):
    return base64.b64encode(np.clip(np.nan_to_num(a) / hi * 255, 0, 255).astype(np.uint8).tobytes()).decode()


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).astype(np.uint8).tobytes()).decode()


def jpg(img):
    im = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 72])[1]).decode()


import argparse  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None); a = ap.parse_args()
DATA = ROOT / "demo_compare" / "data.json"
out = json.loads(DATA.read_text()) if a.only else dict(grid=57, emax=EMAX, errmax=0.3, scenarios=[])
for key, case, title, text in SCEN:
    if a.only and key != a.only:
        continue
    if case:
        frames, p = load_case(ROOT / "data" / "testset", case)
    else:
        p = SeqParams(seed=400, n_frames=7, EXX_MAX=0.05, DRIFT_STEP=2.0)
        frames, p = make_sequence(p)
    g = Grid()
    X, Y = g.X.astype(float), g.Y.astype(float)
    dic = FullDIC(frames[0], g, warm=True)
    if key == "scan":  # same row correction for both methods, so the comparison is fair
        dic = ScanCorrected(dic)
    ours = LiveDIC(frames[0], cfg=load_cfg(flow="always", flow_prior=True), step=8, margin=28)
    sc = dict(key=key, title=title, text=text, n=len(frames) - 1, frames=[])
    onset = None
    for n in range(1, len(frames)):
        d = dic(frames[n]); o = ours(frames[n])
        u, v = displacement(X, Y, n, p)
        tx, ty, txy = gt_strain(X, Y, n, p)
        eq_t = equivalent_strain(tx, ty, txy)
        _, _, _, eq_d = strain_from_grid(d["U"], d["V"], g.step)
        ok = ~near_crack(X, Y, n, p, 23)
        err_d = np.hypot(d["U"] - u, d["V"] - v); err_o = np.hypot(o["u_px"] - u, o["v_px"] - v)
        if p.CRACK_OPEN and load_of(n, p) >= p.CRACK_T0 and case in ("T13_precursor_crack",) and onset is None:
            onset = n
        flags = (o["warning"] | o["forecast_warning"]).astype(np.uint8) + 2 * o["crack"].astype(np.uint8)
        sc["frames"].append(dict(
            img=jpg(frames[n]), eq_d=q(eq_d, EMAX), eq_o=q(o["eeq"], EMAX), eq_t=q(eq_t, EMAX),
            er_d=q(err_d, 0.3), er_o=q(err_o, 0.3), conf=q(o["confidence"], 1.0), flags=b64(flags),
            ms_d=round(d["ms"]), ms_o=round(o["runtime_ms"]), sub_o=round(o["n_subsets"] / g.n, 3),
            rmse_d=round(float(np.sqrt(np.mean(err_d[ok] ** 2))), 4), rmse_o=round(float(np.sqrt(np.mean(err_o[ok] ** 2))), 4),
            warn=len(o["warning_regions"]), eta=(float(np.nanmin(o["eta_frames"])) if np.isfinite(o["eta_frames"]).any() else None)))
        print(key, n, sc["frames"][-1]["rmse_d"], sc["frames"][-1]["rmse_o"], sc["frames"][-1]["ms_d"], sc["frames"][-1]["ms_o"], flush=True)
    sc["crack_onset"] = onset
    if a.only:
        out["scenarios"] = [sc if s["key"] == key else s for s in out["scenarios"]]
    else:
        out["scenarios"].append(sc)
DATA.write_text(json.dumps(out, separators=(",", ":")))
print("wrote", DATA.stat().st_size)
