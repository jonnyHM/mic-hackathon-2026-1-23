"""Grid, strain computation and the full-DIC / optical-flow baselines."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from .icgn import Reference, global_shift, icgn, integer_search, prepare_current


@dataclass
class Grid:
    H: int = 512
    W: int = 512
    step: int = 8
    margin: int = 28

    def __post_init__(self):
        self.xs = np.arange(self.margin, self.W - self.margin, self.step)
        self.ys = np.arange(self.margin, self.H - self.margin, self.step)
        X, Y = np.meshgrid(self.xs, self.ys)
        self.X, self.Y = X, Y
        self.shape = X.shape
        self.centres = np.stack([X.ravel(), Y.ravel()], 1).astype(int)
        self.n = len(self.centres)


def strain_from_grid(U, V, step, win=5):
    """Small-strain tensor from gridded displacements by a local least-squares plane fit over win x win
    nodes (strain window = (win-1)*step + 1 px). Returns exx, eyy, exy, equivalent (von Mises) strain."""
    h = win // 2
    k = np.arange(-h, h + 1, dtype=float) * step
    kx = (k / (k ** 2).sum())[None, :] * np.ones((win, 1)) / win  # d/dx kernel, averaged over rows
    ky = kx.T

    def d(F, ker):
        return ndimage.correlate(F, ker, mode="nearest")

    exx = d(U, kx); eyy = d(V, ky)
    exy = 0.5 * (d(U, ky) + d(V, kx))
    eeq = equivalent_strain(exx, eyy, exy)
    return exx, eyy, exy, eeq


def green_lagrange_from_grid(U, V, step, win=5):
    """Green-Lagrange strain for large deformations, from the same local plane-fit gradients as
    strain_from_grid: Exx = ux + (ux^2 + vx^2)/2, Eyy = vy + (uy^2 + vy^2)/2,
    Exy = (uy + vx)/2 + (ux*uy + vx*vy)/2. Equals the small-strain tensor to first order."""
    h = win // 2
    k = np.arange(-h, h + 1, dtype=float) * step
    kx = (k / (k ** 2).sum())[None, :] * np.ones((win, 1)) / win
    ky = kx.T

    def d(F, ker):
        return ndimage.correlate(F, ker, mode="nearest")

    ux, uy, vx, vy = d(U, kx), d(U, ky), d(V, kx), d(V, ky)
    Exx = ux + 0.5 * (ux ** 2 + vx ** 2)
    Eyy = vy + 0.5 * (uy ** 2 + vy ** 2)
    Exy = 0.5 * (uy + vx) + 0.5 * (ux * uy + vx * vy)
    return Exx, Eyy, Exy


def equivalent_strain(exx, eyy, exy):
    """Von Mises equivalent strain for plane, incompressible-style definition (as in common DIC tools):
    sqrt(2/3 * (e_dev : e_dev)) with ezz = -(exx + eyy)."""
    ezz = -(exx + eyy)
    m = (exx + eyy + ezz) / 3
    return np.sqrt(2 / 3 * ((exx - m) ** 2 + (eyy - m) ** 2 + (ezz - m) ** 2 + 2 * exy ** 2))


def strain_init_params(U, V, step):
    """Affine IC-GN start parameters (ux, uy, vx, vy) from a gridded field via np.gradient."""
    uy, ux = np.gradient(U, step)
    vy, vx = np.gradient(V, step)
    return ux, uy, vx, vy


class FullDIC:
    """Classical subset DIC on every grid node.
    warm=False: integer ZNCC search around the global phase-correlation shift, then IC-GN (cold start).
    warm=True : IC-GN started from the previous frame's result (standard practice in sequences)."""

    def __init__(self, ref, grid: Grid, M=15, warm=True, radius=8):
        self.R = Reference(ref)
        self.R.precompute(grid.centres, M)  # reference-only, once per test
        self.ref = ref
        self.grid, self.M, self.warm, self.radius = grid, M, warm, radius
        self.prev = None

    def __call__(self, cur):
        g = self.grid
        t0 = time.perf_counter()
        gc = prepare_current(cur)
        p0 = np.zeros((g.n, 6))
        if self.warm and self.prev is not None:
            p0 = self.prev.copy()
            extra = 0
        else:
            s = global_shift(self.ref, cur)
            d, _ = integer_search(self.ref, cur, g.centres, self.M, np.tile(s, (g.n, 1)), self.radius)
            p0[:, 0], p0[:, 3] = d[:, 0], d[:, 1]
        p, zncc, its, conv = icgn(self.R, gc, g.centres, p0, self.M, ids=np.arange(g.n))
        ms = (time.perf_counter() - t0) * 1e3
        self.prev = p
        U = p[:, 0].reshape(g.shape); V = p[:, 3].reshape(g.shape)
        return dict(U=U, V=V, zncc=zncc.reshape(g.shape), ms=ms, n_subsets=g.n, iters=int(its.sum()),
                    measured=np.ones(g.shape, bool))


class OpticalFlow:
    """OpenCV dense optical flow from the reference to the current image, sampled at grid nodes.
    kind: 'dis' (DIS, preset MEDIUM, warm-started from the previous flow) or 'farneback'."""

    def __init__(self, ref, grid: Grid, kind="dis"):
        self.ref = ref
        self.grid, self.kind = grid, kind
        self.prev = None
        if kind == "dis":
            self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def __call__(self, cur):
        t0 = time.perf_counter()
        if self.kind == "dis":
            if self.prev is not None:
                self.dis.setUseSpatialPropagation(True)
                flow = self.dis.calc(self.ref, cur, self.prev.copy())
            else:
                flow = self.dis.calc(self.ref, cur, None)
        else:
            flow = cv2.calcOpticalFlowFarneback(self.ref, cur, None, 0.5, 4, 21, 7, 7, 1.5, 0)
        ms = (time.perf_counter() - t0) * 1e3
        self.prev = flow
        g = self.grid
        U = flow[g.Y, g.X, 0].astype(float); V = flow[g.Y, g.X, 1].astype(float)
        return dict(U=U, V=V, zncc=np.full(g.shape, np.nan), ms=ms, n_subsets=0, iters=0,
                    measured=np.zeros(g.shape, bool))


class OpenPIV:
    """PIV baseline: OpenPIV extended-search-area cross-correlation (translation only, Gaussian sub-pixel
    peak), 32 px windows, 24 px overlap (8 px step, same as the DIC grid), 48 px search area, reference ->
    current image; vectors interpolated (bilinear) to the grid nodes."""

    def __init__(self, ref, grid: Grid, window=32, overlap=24, search=48):
        self.ref, self.grid = ref, grid
        self.w, self.o, self.s = window, overlap, search

    def __call__(self, cur):
        from openpiv import pyprocess as pp
        from scipy.interpolate import RegularGridInterpolator
        t0 = time.perf_counter()
        u, v, s2n = pp.extended_search_area_piv(self.ref.astype(np.int32), cur.astype(np.int32),
                                                window_size=self.w, overlap=self.o, search_area_size=self.s,
                                                sig2noise_method="peak2peak", subpixel_method="gaussian")
        x, y = pp.get_coordinates(self.ref.shape, self.s, self.o)
        g = self.grid
        out = []
        for F in (u, v):  # pyprocess: v positive downwards (image rows), checked with a known shift
            f = RegularGridInterpolator((y[:, 0], x[0]), np.nan_to_num(F), bounds_error=False, fill_value=None)
            out.append(f(np.stack([g.Y.ravel(), g.X.ravel()], 1)).reshape(g.shape))
        ms = (time.perf_counter() - t0) * 1e3
        return dict(U=out[0], V=out[1], zncc=np.full(g.shape, np.nan), ms=ms, n_subsets=int(u.size), iters=0,
                    measured=np.zeros(g.shape, bool))


def scan_row_offsets(U, min_valid=8):
    """Row-wise scan distortion estimate for an SEM raster (fast scan along x, rows acquired in sequence).

    A beam/stage drift during the raster shifts each image row as a whole, so it adds a function d(y) to the
    measured displacement that is constant along every row. Material fields are not constant along rows, so
    d is estimated from the median (over x) of the difference between adjacent node rows, summed over rows.
    The linear part of d is removed: a constant or linear-in-y term is indistinguishable from rigid motion and
    rotation of the specimen, which are real and are kept. Returns d with the shape of the node rows (n_rows,).
    """
    diff = np.diff(U, axis=0)
    ok = np.isfinite(diff).sum(1) >= min_valid
    step = np.where(ok, np.nanmedian(np.where(np.isfinite(diff), diff, np.nan), axis=1), 0.0)
    d = np.concatenate([[0.0], np.cumsum(step)])
    y = np.arange(d.size, dtype=float)
    A = np.stack([np.ones_like(y), y], 1)
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    return d - A @ coef


class ScanCorrected:
    """Wrap any method: subtract the estimated row-wise scan distortion from U and V after each frame."""

    def __init__(self, base):
        self.base = base

    def __call__(self, cur):
        import time
        r = dict(self.base(cur))
        t0 = time.perf_counter()
        du = scan_row_offsets(r["U"]); dv = scan_row_offsets(r["V"])
        r["U"] = r["U"] - du[:, None]; r["V"] = r["V"] - dv[:, None]
        r["scan_offset"] = np.hypot(du, dv)
        if "sigma" in r:  # the mean of the distortion over the frame looks like rigid motion and stays in U, V:
            # widen sigma by half the size of the distortion found (factor 0.5 is a judgement, not tuned)
            extra = 0.5 * float(np.sqrt(np.mean(du ** 2 + dv ** 2)))
            r["sigma"] = np.sqrt(r["sigma"] ** 2 + extra ** 2)
            r["conf"] = np.where(r["conf"] > 0, 1 - np.exp(-0.05 ** 2 / (2 * r["sigma"] ** 2)), 0.0)
        r["ms"] = r["ms"] + (time.perf_counter() - t0) * 1e3
        return r


def bin_image(img, b):
    """b x b block mean (fewer pixels to analyse)."""
    H, W = img.shape
    if b == 1:
        return np.asarray(img, np.float32)
    return np.asarray(img, np.float32)[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b).mean((1, 3))


class MixedResDIC:
    """Subset DIC on every node, but on b x b binned images except where it matters.

    Fine (full resolution) nodes: where the previous frame showed a high strain gradient (> grad_thr per node
    step), a low ZNCC (crack, pattern change) or a large departure from the local mean increment, dilated by one
    node; plus any node whose binned result has a low ZNCC in the current frame (same-frame fallback).
    All other nodes are correlated on the binned images with the same physical subset size (4x fewer pixels at
    b = 2). The first frame is correlated at full resolution everywhere.
    """

    def __init__(self, ref, grid: Grid, M=15, b=2, grad_thr=0.002, zncc_drop=0.02, act_thr=0.03, M_grad=None, flow_init=False):
        self.grid, self.M, self.b, self.M_grad = grid, M, b, M_grad
        # flow_init: start IC-GN from DIS optical flow every frame (robust to large load steps), not from the
        # previous frame
        self.flow = OpticalFlow(np.clip(np.round(ref), 0, 255).astype(np.uint8), grid, 'dis') if flow_init else None
        self.grad_thr, self.zncc_drop, self.act_thr = grad_thr, zncc_drop, act_thr
        self.ref = np.asarray(ref, np.float32)
        self.Rf = Reference(self.ref); self.Rf.precompute(grid.centres, M)
        if M_grad:  # smaller full-resolution subsets where the strain gradient is high (bands)
            self.Rg = Reference(self.ref); self.Rg.precompute(grid.centres, M_grad)
        self.refb = bin_image(self.ref, b)
        xb = (grid.centres - (b - 1) / 2) / b
        self.cb = np.round(xb).astype(int)
        self.delta = (b * self.cb + (b - 1) / 2) - grid.centres  # coarse subset centre - node, original px
        self.Mb = max(M // b, 3)
        self.Rb = Reference(self.refb); self.Rb.precompute(self.cb, self.Mb)
        self.prev = None; self.prev_inc = None; self.zmed = None

    def _coarse(self, gcb, idx, p_full):
        b, d = self.b, self.delta[idx]
        p0 = p_full[idx].copy()  # (u, ux, uy, v, vx, vy) at the node, original px
        p0[:, 0] += p0[:, 1] * d[:, 0] + p0[:, 2] * d[:, 1]  # move to the coarse subset centre
        p0[:, 3] += p0[:, 4] * d[:, 0] + p0[:, 5] * d[:, 1]
        p0[:, 0] /= b; p0[:, 3] /= b
        p, z, its, _ = icgn(self.Rb, gcb, self.cb[idx], p0, self.Mb, ids=idx)
        p = p.copy(); p[:, 0] *= b; p[:, 3] *= b
        p[:, 0] -= p[:, 1] * d[:, 0] + p[:, 2] * d[:, 1]
        p[:, 3] -= p[:, 4] * d[:, 0] + p[:, 5] * d[:, 1]
        return p, z, its

    def __call__(self, cur):
        g = self.grid
        t0 = time.perf_counter()
        cur = np.asarray(cur, np.float32)
        gc = prepare_current(cur)
        n = g.n
        if self.prev is None:
            s = global_shift(self.ref, cur)
            dd, _ = integer_search(self.ref, cur, g.centres, self.M, np.tile(s, (n, 1)), 8)
            p0 = np.zeros((n, 6)); p0[:, 0], p0[:, 3] = dd[:, 0], dd[:, 1]
            p, z, its, _ = icgn(self.Rf, gc, g.centres, p0, self.M, ids=np.arange(n))
            fine = np.ones(n, bool); iters = int(its.sum())
        else:
            U, V = self.prev[:, 0].reshape(g.shape), self.prev[:, 3].reshape(g.shape)
            _, _, _, eeq = strain_from_grid(U, V, g.step)
            gy, gx = np.gradient(eeq)
            lowz = ndimage.binary_dilation(self.zprev.reshape(g.shape) < self.zmed - self.zncc_drop, iterations=2)
            steep = (ndimage.binary_dilation(np.hypot(gx, gy) > self.grad_thr, iterations=1) & ~lowz).ravel()
            flag = np.hypot(gx, gy) > self.grad_thr
            flag |= self.zprev.reshape(g.shape) < self.zmed - self.zncc_drop
            if self.prev_inc is not None:
                du, dv = self.prev_inc
                dev = np.hypot(du - ndimage.uniform_filter(du, 5), dv - ndimage.uniform_filter(dv, 5))
                flag |= dev > self.act_thr
            fine = ndimage.binary_dilation(flag, iterations=1).ravel()
            start = self.prev
            if self.flow is not None:
                fr = self.flow(np.clip(np.round(cur), 0, 255).astype(np.uint8))
                ux, uy, vx, vy = strain_init_params(fr["U"], fr["V"], g.step)
                start = np.stack([fr["U"].ravel(), ux.ravel(), uy.ravel(), fr["V"].ravel(), vx.ravel(), vy.ravel()], 1)
            p = start.copy(); z = np.ones(n); iters = 0
            ic = np.where(~fine)[0]
            if ic.size:
                gcb = prepare_current(bin_image(cur, self.b))
                pc, zc, its = self._coarse(gcb, ic, start)
                p[ic], z[ic] = pc, zc; iters += int(its.sum())
                bad = ic[zc < self.zmed - 2 * self.zncc_drop]  # same-frame fallback to full resolution
                fine[bad] = True
            if self.M_grad:
                ids_ = np.where(fine & steep)[0]
                if ids_.size:
                    pg, zg, its, _ = icgn(self.Rg, gc, g.centres[ids_], start[ids_], self.M_grad, ids=ids_)
                    p[ids_], z[ids_] = pg, zg; iters += int(its.sum())
                    fine_done = np.zeros(n, bool); fine_done[ids_] = True
                    fine_rest = fine & ~fine_done
                else:
                    fine_rest = fine
            else:
                fine_rest = fine
            idf = np.where(fine_rest)[0]
            if idf.size:
                pf, zf, its, _ = icgn(self.Rf, gc, g.centres[idf], start[idf], self.M, ids=idf)
                p[idf], z[idf] = pf, zf; iters += int(its.sum())
        if self.prev is not None:
            self.prev_inc = ((p[:, 0] - self.prev[:, 0]).reshape(g.shape), (p[:, 3] - self.prev[:, 3]).reshape(g.shape))
        self.prev, self.zprev = p, z
        if self.zmed is None:
            self.zmed = float(np.median(z))
        ms = (time.perf_counter() - t0) * 1e3
        return dict(U=p[:, 0].reshape(g.shape), V=p[:, 3].reshape(g.shape), zncc=z.reshape(g.shape), ms=ms,
                    n_subsets=int(fine.sum()), iters=iters, measured=np.ones(g.shape, bool),
                    fine=fine.reshape(g.shape))
