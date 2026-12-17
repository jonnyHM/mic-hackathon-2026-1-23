"""Edge-detection idea as a crack detector, tested against the ZNCC crack flag.

Per frame: warp the current image back onto the reference with the dense DIS flow (cv2.remap), take Canny
edges of both, keep current edges that have no reference edge within 2 px ("new edges"). A node is flagged
when the share of new-edge pixels in its 17 x 17 window exceeds `thr`, for 2 consecutive frames.
Truth: the crack is open at a node when the node is within 12 px of the crack line above the tip.
Reports, per case: crack onset frame, first edge flag near the crack, first ZNCC flag (full DIC, ZNCC < 0.95,
from the same run), and frames with edge flags farther than 40 px from the crack (false flags).
python scripts/eval_edge_crack.py [cases] -> results/edge_crack.csv"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dic.fields import FullDIC, Grid  # noqa: E402
from dic.synth import crack_state, load_of  # noqa: E402
from score_testset import load_case  # noqa: E402

THR = 0.04


def new_edges(ref, cur, flow):
    H, W = ref.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    back = cv2.remap(cur, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    e0 = cv2.Canny(cv2.GaussianBlur(ref, (5, 5), 1.2), 40, 100) > 0
    e1 = cv2.Canny(cv2.GaussianBlur(back, (5, 5), 1.2), 40, 100) > 0
    near = cv2.dilate(e0.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return (e1 & ~near).astype(np.float32)


def main():
    cases = (sys.argv[1] if len(sys.argv) > 1 else
             "T03_crack,T04_combined,T13_precursor_crack,T01_uniform,T02_band,T14_weak_spots,T06_blur_focus,T08_sem_drift_scan").split(",")
    g = Grid()
    rows = []
    for case in cases:
        frames, p = load_case(ROOT / "data" / "testset", case)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dic = FullDIC(frames[0], g, warm=True)
        prev, flow = None, None
        onset = next((n for n in range(p.n_frames) if crack_state(load_of(n, p), p)[1] > 0), None)
        xc = p.CRACK_X * p.W
        first_edge = first_z = None
        fa = 0
        ms = []
        for n in range(1, len(frames)):
            flow = dis.calc(frames[0], frames[n], None if flow is None else flow.copy())
            import time
            t0 = time.perf_counter()
            ne = new_edges(frames[0], frames[n], flow)
            frac = cv2.blur(ne, (17, 17))[g.Y, g.X]
            ms.append((time.perf_counter() - t0) * 1e3)
            hot = frac > THR
            flag = hot & (prev if prev is not None else np.zeros_like(hot))
            prev = hot
            z = dic(frames[n])["zncc"] < 0.95
            tip = crack_state(load_of(n, p), p)[0]
            near = (np.abs(g.X - xc) < 24) & (g.Y < max(tip, 0.45 * p.H) + 24) if p.CRACK_OPEN > 0 else np.zeros(g.shape, bool)
            if flag[near].any() and first_edge is None:
                first_edge = n
            if z[near].any() and first_z is None and onset is not None:
                first_z = n
            far = flag & ~((np.abs(g.X - xc) < 40) & (g.Y < 0.5 * p.H + 40) if p.CRACK_OPEN > 0 else np.zeros(g.shape, bool))
            fa += int(far.any())
        row = dict(case=case, crack_onset=onset, first_edge_flag=first_edge, first_zncc_flag=first_z,
                   edge_false_flag_frames=fa, n_frames=len(frames) - 1, edge_ms=round(float(np.mean(ms)), 1))
        rows.append(row); print(row, flush=True)
    with open(ROOT / "results" / "edge_crack.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
