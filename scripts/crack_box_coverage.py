"""Does the 40x focus box keep up with a growing crack? (teammates' question, 2026-12-16)
Held-out crack cases, simulated acquisition as eval_warning.py --acq focus_strict (each image uses the boxes chosen
from the previous image). Per image after the crack opens: share of the true open-crack nodes inside the boxes,
whether the true tip is inside, and the box area. Optional --grow: extend the box from the flagged crack tip along
the crack direction by the last tip advance + 2 nodes (fix candidate). Writes results/crack_box_coverage{tag}.csv."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dic.api import LiveDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.synth import crack_state, load_of, near_crack  # noqa: E402
from eval_warning import acquire, focus_cover  # noqa: E402
from score_testset import load_case  # noqa: E402


def grow_along_crack(cover, crack, prev_len):
    """Extend the box past the deepest flagged crack node by the last growth (in nodes) + 2, in both
    directions along the flagged crack's main axis."""
    if not crack.any():
        return cover
    ys, xs = np.nonzero(crack)
    ext = int(prev_len) + 2
    out = cover.copy()
    if np.ptp(ys) >= np.ptp(xs):  # crack runs along y
        r0, r1 = max(ys.min() - ext, 0), min(ys.max() + ext + 1, cover.shape[0])
        out[r0:r1, max(xs.min() - 2, 0):xs.max() + 3] = True
    else:
        c0, c1 = max(xs.min() - ext, 0), min(xs.max() + ext + 1, cover.shape[1])
        out[max(ys.min() - 2, 0):ys.max() + 3, c0:c1] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="T03_crack,T04_combined,T13_precursor_crack,T15_everything")
    ap.add_argument("--grow", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rows = []
    for case in a.cases.split(","):
        frames, p = load_case(str(ROOT / "data" / "testset"), case)
        live = LiveDIC(frames[0], cfg=load_cfg())
        g = live.grid
        rng = np.random.default_rng(12345)
        cover, last_extent, prev_extent = None, 0, 0
        for n in range(1, len(frames)):
            used = cover
            o = live(acquire(frames[n], p, g, cover, "focus_strict", rng))
            truth = near_crack(g.X.astype(float), g.Y.astype(float), n, p, g.step / 2)
            tip, open0 = crack_state(load_of(n, p), p)
            if truth.any():
                tip_node = (np.argmin(np.abs(g.ys - min(tip, g.ys[-1]))), np.argmin(np.abs(g.xs - p.CRACK_X * p.W)))
                inside = used if used is not None else np.zeros(g.shape, bool)
                rows.append(dict(case=case, grow=a.grow, image=n, tip_y_px=round(tip, 1), crack_nodes=int(truth.sum()),
                                 share_in_box=round(float(inside[truth].mean()), 3), tip_in_box=bool(inside[tip_node]),
                                 flagged_crack_nodes=int(o["crack"].sum()), box_area=round(float(inside.mean()), 3)))
                print(rows[-1], flush=True)
            cover = focus_cover(o, use_conf=False)
            if a.grow:
                ext = int(np.ptp(np.nonzero(o["crack"])[0])) if o["crack"].any() else 0
                cover = grow_along_crack(cover, o["crack"], max(ext - prev_extent, 0))
                prev_extent = ext
    with open(ROOT / "results" / f"crack_box_coverage{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
