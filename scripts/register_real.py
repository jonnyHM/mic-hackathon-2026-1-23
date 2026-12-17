"""Similarity registration (scale, rotation, shift) between the real images with SIFT + RANSAC.
Tests whether the 2500x images are a crop / zoom of each other or of the 1000x image.
python scripts/register_real.py -> results/real_registration.json"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
d1 = np.load(ROOT / "data" / "real" / "sem1000x.npz"); d2 = np.load(ROOT / "data" / "real" / "x2500.npz")
IM = {"1000x_ref": d1["ref"], "1000x_cur": d1["cur"], "2500x_ref": d2["ref"], "2500x_cur": d2["cur"]}


def u8(a):
    a = a.astype(float); a = (a - a.min()) / (np.ptp(a) + 1e-9) * 255
    return a.astype(np.uint8)


sift = cv2.SIFT_create(nfeatures=8000)
kp = {k: sift.detectAndCompute(u8(v), None) for k, v in IM.items()}
out = {}
for a, b in [("2500x_ref", "2500x_cur"), ("1000x_ref", "1000x_cur"), ("1000x_ref", "2500x_ref"),
             ("1000x_cur", "2500x_cur"), ("1000x_ref", "2500x_cur")]:
    (ka, da), (kb, db) = kp[a], kp[b]
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x for x, y in m if x.distance < 0.75 * y.distance]
    res = dict(n_good=len(good))
    if len(good) >= 10:
        pa = np.float32([ka[x.queryIdx].pt for x in good]); pb = np.float32([kb[x.trainIdx].pt for x in good])
        A, inl = cv2.estimateAffinePartial2D(pb, pa, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if A is not None:
            s = float(np.hypot(A[0, 0], A[1, 0])); th = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
            res.update(scale_b_to_a=round(s, 4), rotation_deg=round(th, 3), shift_px=[round(float(A[0, 2]), 1), round(float(A[1, 2]), 1)],
                       inliers=int(inl.sum()), inlier_frac=round(float(inl.mean()), 3))
    out[f"{a} <- {b}"] = res
    print(a, b, res, flush=True)
out["shapes"] = {k: list(v.shape) for k, v in IM.items()}
(ROOT / "results" / "real_registration.json").write_text(json.dumps(out, indent=1))
