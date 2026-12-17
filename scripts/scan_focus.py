"""Focused SEM acquisition (ESTIMATED): fast low-averaging frame everywhere, then a reduced raster (rectangle) at
full averaging over the uncertain / warned region, using the SEM's Reduced Raster mode (present in the 1000x
metadata: Red.Raster W/H/position). A reduced raster is a rectangle, so it covers more than the flagged nodes.

Policies per frame of the demo sequence (demo/data.json; flagged = stage-1 adaptive nodes (critical, moved,
watched) or fallback nodes, minus the fixed lattice, as in scan_budget.py):
- scattered: re-scan only the flagged rows/nodes (lower bound, as in scan_budget.py);
- one_rect: one bounding rectangle around all flagged nodes;
- k_rects: one rectangle per connected flagged region (dilated by 1 node), up to 3 rectangles;
- focus_k_rects: up to 3 rectangles around warned, cracked or low-confidence (< 0.5) nodes only, 2-node margin.
Frame time T = 30.4 min * (N_low / 40 + area fraction at 40x). ASSUMED: time proportional to scanned area x averages,
no stage-move or settling overhead. N_low from results/scan_budget.json (MEASURED DIC error <= 0.05 px).
Writes results/scan_focus.json.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_warning import crack_extent, grow_along_crack  # noqa: E402
T40, N40 = 30.4, 40


def rect_frac(mask, k=None):
    if not mask.any():
        return np.zeros(mask.shape, bool)
    if k is None:
        ys, xs = np.nonzero(mask)
        cover = np.zeros(mask.shape, bool); cover[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
        return cover
    lab, n = ndimage.label(ndimage.binary_dilation(mask, iterations=1))
    sl = ndimage.find_objects(lab)
    sizes = sorted(((lab == i + 1).sum(), s) for i, s in enumerate(sl))[::-1]
    cover = np.zeros(mask.shape, bool)
    for _, s in sizes[:k]:
        cover[s] = True
    rest = mask & ~cover  # flagged nodes outside the k largest regions: one more bounding box
    if rest.any():
        ys, xs = np.nonzero(rest)
        cover[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return cover


def main():
    sb = json.loads((ROOT / "results" / "scan_budget.json").read_text())
    nlow = sb["N_low"]
    D = json.loads((ROOT / "demo" / "data.json").read_text())
    n = int(round(np.sqrt(len(base64.b64decode(D["frames"][1]["stage"])))))
    lat = np.zeros((n, n), bool); lat[::4, ::4] = True
    out = {"scattered": [], "one_rect": [], "k_rects": [], "focus_k_rects": []}
    dec = lambda f, k: np.frombuffer(base64.b64decode(f[k]), np.uint8).reshape(n, n)  # noqa: E731
    prev_ext = 0
    for f in D["frames"][1:]:
        st = np.frombuffer(base64.b64decode(f["stage"]), np.uint8).reshape(n, n)
        m = ((st == 9) | (st == 1)) & ~lat
        out["scattered"].append(m.mean())
        out["one_rect"].append(rect_frac(m).mean())
        out["k_rects"].append(rect_frac(m, 3).mean())
        # focus: only where it matters for the measurement: warned, cracked or low-confidence nodes (conf < 0.5),
        # with a 2-node margin for growth; everything else keeps the fast low-averaging frame
        foc = (dec(f, "warn") > 0) | (dec(f, "crack") > 0) | (dec(f, "conf") < 128)
        foc = ndimage.binary_dilation(foc, iterations=2) if foc.any() else foc
        cov = rect_frac(foc, 3)
        crack = dec(f, "crack") > 0
        ext = crack_extent(crack)
        cov = grow_along_crack(cov, crack, max(ext - prev_ext, 0))  # keep the growing crack tip inside
        prev_ext = ext
        out["focus_k_rects"].append(cov.mean())
    res = dict(N_low=nlow, frame_min_full=T40, assumption="time proportional to area x averages, no overhead")
    for k, v in out.items():
        fm = float(np.mean(v))
        t = T40 * (nlow / N40 + fm)
        res[k] = dict(area_frac_mean=round(fm, 3), area_frac_max=round(float(np.max(v)), 3),
                      frame_min=round(t, 2), saving=round(1 - t / T40, 3))
    (ROOT / "results" / "scan_focus.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
