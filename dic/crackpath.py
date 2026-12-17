"""Crack-tip tracking and path forecast, to steer a focused SEM acquisition ahead of a growing crack.

Per image, from the LiveDIC output:
- crack nodes = the low-ZNCC crack flag; the largest connected group is the crack;
- mouth = its node closest to the image border, tip = its node farthest from the mouth;
- growth direction at the tip = perpendicular to the largest principal strain direction there (maximum tangential
  stress criterion, Erdogan & Sih 1963: a mode-I crack grows normal to the largest principal stress), with the sign
  pointing away from the mouth; averaged with the mouth-to-tip direction for stability;
- speed = median of the last tip advances (px per image).
Forecast k images ahead: tip + k * speed * direction. Focus window: the rectangle covering the current tip and the
forecast tip, padded by `pad` px; this is what a reduced raster would scan at full line averaging.
"""
import numpy as np
from scipy import ndimage


class CrackTracker:
    def __init__(self, grid_x, grid_y, horizon=3, pad=48, min_nodes=2):
        self.gx, self.gy = np.asarray(grid_x, float), np.asarray(grid_y, float)
        self.horizon, self.pad, self.min_nodes = horizon, pad, min_nodes
        self.tips = []  # (frame, x, y)
        self.W = self.gx[-1] + self.gx[0]; self.H = self.gy[-1] + self.gy[0]

    def update(self, n, crack, exx, eyy, exy, z=None, z_thr=3.0):
        """crack: bool node mask; strains: node arrays (NaN allowed). Returns None or a dict with tip, direction,
        speed, forecast tip and focus window (x0, y0, x1, y1) in px."""
        if crack is None or crack.sum() < self.min_nodes:
            return None
        lab, k = ndimage.label(crack, structure=np.ones((3, 3)))
        if k == 0:
            return None
        big = np.argmax(ndimage.sum(crack, lab, range(1, k + 1))) + 1
        rr, cc = np.nonzero(lab == big)
        if len(rr) < self.min_nodes:
            return None
        X, Y = self.gx[cc], self.gy[rr]
        border = np.minimum.reduce([X, Y, self.W - X, self.H - Y])
        m = np.argmin(border)
        d = np.hypot(X - X[m], Y - Y[m])
        t = np.argmax(d)
        tip = np.array([X[t], Y[t]]); mouth = np.array([X[m], Y[m]])
        # principal direction around the tip (3x3 nodes, NaN-safe)
        r0, c0 = rr[t], cc[t]
        sl = (slice(max(r0 - 1, 0), r0 + 2), slice(max(c0 - 1, 0), c0 + 2))
        a, b, c = (np.nanmean(e[sl]) for e in (exx, eyy, exy))
        th = 0.5 * np.arctan2(2 * c, a - b) if np.isfinite(a + b + c) else 0.0
        grow = np.array([-np.sin(th), np.cos(th)])  # perpendicular to e1
        axis = tip - mouth
        if np.linalg.norm(axis) > 0:
            axis = axis / np.linalg.norm(axis)
            if grow @ axis < 0:
                grow = -grow
            dirn = grow + axis
            dirn = dirn / (np.linalg.norm(dirn) + 1e-12)
        else:
            dirn = grow
        if z is not None:  # the crack flag (low ZNCC) lags the tip, where the gap is still narrow: march on along the
            # growth direction while the strain concentration (warning z-score) stays high within 1 node of the path
            step = self.gx[1] - self.gx[0]
            zz = np.nan_to_num(z, nan=0.0)
            p = tip.copy()
            for _ in range(64):
                q = p + step * dirn
                c = int(round((q[0] - self.gx[0]) / step)); r = int(round((q[1] - self.gy[0]) / step))
                if not (0 <= r < zz.shape[0] and 0 <= c < zz.shape[1]):
                    break
                if zz[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].max() < z_thr:
                    break
                p = q
            tip = p
        self.tips.append((n, tip[0], tip[1]))
        adv = [np.hypot(x1 - x0, y1 - y0) / max(n1 - n0, 1)
               for (n0, x0, y0), (n1, x1, y1) in zip(self.tips[-4:-1], self.tips[-3:])]
        speed = float(np.median(adv)) if adv else 0.0
        fc = tip + self.horizon * speed * dirn
        x0, x1 = sorted([tip[0], fc[0]]); y0, y1 = sorted([tip[1], fc[1]])
        win = (max(x0 - self.pad, 0), max(y0 - self.pad, 0), min(x1 + self.pad, self.W), min(y1 + self.pad, self.H))
        return dict(tip=tip, mouth=mouth, direction=dirn, speed=speed, forecast=fc, window=win)
