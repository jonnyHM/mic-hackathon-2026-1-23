"""Feature-based variant: track the speckle dots themselves instead of rectangular subsets.

Reference: dots = local maxima of the lightly smoothed image above a contrast threshold. Each dot is tracked
with a small IC-GN subset centred on it, warm-started from its previous displacement.
Field: moving least squares (local affine fit with Gaussian weights, sigma = mls_sigma px) evaluated at the
DIC grid nodes, computed with Gaussian filters on splatted moment images. A dot is dropped when its ZNCC < 0.9.

Optional contrast enhancement (`enhance`): 'clahe' (cv2 CLAHE) or 'unsharp' (unsharp mask), applied to both
images before detection and tracking.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from scipy import ndimage

from .fields import Grid


def enhance_img(img, how):
    if how is None:
        return img
    if how == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    if how == "unsharp":
        b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 3)
        return np.clip(img.astype(np.float32) * 1.8 - 0.8 * b, 0, 255).astype(np.uint8)
    raise ValueError(how)


class DotTracker:
    """Speckle dots as features. A centroid iteration does not converge on a dense speckle (it walks to
    neighbouring dots: MEASURED 0.04-0.6 px self-drift on the reference), so each dot is tracked with a small
    (2*Mf+1)^2 IC-GN subset centred on the dot (affine, ZNSSD), then the dot displacements are interpolated
    to the grid by moving least squares."""

    def __init__(self, ref, grid: Grid, Mf=5, mls_sigma=8.0, enhance=None, min_sep=4):
        from .icgn import Reference
        self.grid, self.Mf, self.mls_sigma, self.enhance = grid, Mf, mls_sigma, enhance
        f = enhance_img(ref, enhance)
        self.f = f.astype(np.float64)
        sm = ndimage.gaussian_filter(self.f, 1.0)
        mx = ndimage.maximum_filter(sm, size=2 * min_sep + 1)
        thr = sm.mean() + 0.5 * sm.std()
        ys, xs = np.nonzero((sm == mx) & (sm > thr))
        H, W = f.shape
        m = Mf + 12
        keep = (xs > m) & (xs < W - m) & (ys > m) & (ys < H - m)
        self.P0 = np.stack([xs[keep], ys[keep]], 1).astype(int)
        self.n_dots = len(self.P0)
        self.R = Reference(f)
        self.R.precompute(self.P0, Mf)
        self.p = np.zeros((self.n_dots, 6))

    def _mls(self, P, D, valid):
        """Local affine fit of displacement samples D at points P, evaluated at the grid nodes."""
        g = self.grid
        H, W = self.f.shape
        s = self.mls_sigma
        ix = np.clip(np.round(P[valid, 0]).astype(int), 0, W - 1)
        iy = np.clip(np.round(P[valid, 1]).astype(int), 0, H - 1)
        x = P[valid, 0] - W / 2; y = P[valid, 1] - H / 2

        def splat(val):
            img = np.zeros((H, W)); np.add.at(img, (iy, ix), val)
            return ndimage.gaussian_filter(img, s, mode="constant")[g.Y, g.X]

        one = np.ones(valid.sum())
        S = {k: splat(v) for k, v in dict(n=one, x=x, y=y, xx=x * x, xy=x * y, yy=y * y).items()}
        X0 = g.X - W / 2; Y0 = g.Y - H / 2
        A = np.stack([np.stack([S["n"], S["x"], S["y"]], -1),
                      np.stack([S["x"], S["xx"], S["xy"]], -1),
                      np.stack([S["y"], S["xy"], S["yy"]], -1)], -2)  # (h, w, 3, 3)
        A = A + 1e-9 * np.eye(3)
        out = []
        for k in range(2):
            f = D[valid, k]
            b = np.stack([splat(f), splat(f * x), splat(f * y)], -1)
            c = np.linalg.solve(A, b[..., None])[..., 0]
            out.append(c[..., 0] + c[..., 1] * X0 + c[..., 2] * Y0)
        return out[0], out[1], S["n"]

    def __call__(self, cur):
        from .icgn import icgn, prepare_current
        t0 = time.perf_counter()
        gc = prepare_current(enhance_img(cur, self.enhance))
        p, z, its, conv = icgn(self.R, gc, self.P0, self.p, self.Mf, ids=np.arange(self.n_dots))
        valid = (z > 0.9) & np.isfinite(p).all(1)
        D = p[:, [0, 3]]
        U, V, density = self._mls(self.P0.astype(float), D, valid)
        ms = (time.perf_counter() - t0) * 1e3
        self.p = np.where(valid[:, None], p, self.p)
        return dict(U=U, V=V, zncc=np.full(self.grid.shape, np.nan), ms=ms, n_subsets=int(valid.sum()),
                    iters=int(its.sum()), measured=np.zeros(self.grid.shape, bool), density=density)
