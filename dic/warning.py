"""Live localisation / weak-spot early warning from a displacement field and its uncertainty.

Index per node: z = (local equivalent strain - background equivalent strain) / sigma_eps, where
- background = median equivalent strain over the ROI (the specimen-average deformation),
- sigma_eps = 1-sigma uncertainty of the local strain, propagated from the per-node displacement sigma
  through the plane-fit strain kernel (independent node errors assumed), floored at eps_floor.
A node is a hotspot when z > z_thr AND the excess strain > min_excess for `persist` consecutive frames.
Hotspots are grouped into connected regions; each region's centroid is a region of interest to zoom into.
Crack flags (from ZNCC) are reported separately: a hotspot that later turns into a crack flag is a warning
with a lead time.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .fields import equivalent_strain, strain_from_grid


def strain_sigma(sigma_nodes, step, win=5):
    """Propagate per-node displacement sigma (px) to a strain sigma with the plane-fit kernel."""
    h = win // 2
    k = np.arange(-h, h + 1, dtype=float) * step
    kx = (k / (k ** 2).sum())[None, :] * np.ones((win, 1)) / win
    var = ndimage.correlate(sigma_nodes ** 2, kx ** 2, mode="nearest")
    return np.sqrt(var)


class EarlyWarning:
    """Also forecasts: per node, a quadratic in frame index is fitted to the last `window` excess-strain
    values (least squares) and extrapolated `horizon` frames ahead; eta = frames until the forecast excess
    first exceeds crit_excess (a localisation level taken as failure-relevant), np.inf if not within
    max_eta frames. A forecast alarm is raised where eta <= horizon and the node is already a hotspot or
    its forecast z-score exceeds z_thr."""

    def __init__(self, step, z_thr=3.5, min_excess=0.002, persist=1, eps_floor=2e-4, window=6, horizon=5,
                 crit_excess=0.02, max_eta=15, cusum=True, cusum_k=0.001, cusum_h=0.005):
        self.step, self.z_thr, self.min_excess, self.persist, self.eps_floor = step, z_thr, min_excess, persist, eps_floor
        self.window, self.horizon, self.crit, self.max_eta = window, horizon, crit_excess, max_eta
        self.count = None
        self.hist = []
        # CUSUM (Page 1954) on the excess strain: S = max(0, S + excess - k), alarm when S > h. It adds up a
        # small, persistent excess over frames (a slowly softening spot) that a single-frame threshold misses.
        # k = max(cusum_k, 3 sigma_eps) so noise does not accumulate; k and h were set a priori. z_thr, min_excess and
        # persist were tuned once on data/tuneset (seeds 9100+, scripts/tune_warning.py, results/warning_tuning.csv).
        self.cusum, self.cusum_k, self.cusum_h = cusum, cusum_k, cusum_h
        self.S = None

    def forecast(self):
        """(predicted excess `horizon` frames ahead, eta in frames) per node, from the excess history."""
        Hs = np.array(self.hist[-self.window:])
        k = len(Hs)
        if k < 3:
            return None, None
        t = np.arange(k, dtype=float) - (k - 1)
        deg = 2 if k >= 5 else 1
        B = np.vander(t, deg + 1)
        coef = np.linalg.lstsq(B, Hs.reshape(k, -1), rcond=None)[0]  # (deg+1, nodes)
        ts = np.arange(1, self.max_eta + 1, dtype=float)
        pred = np.vander(ts, deg + 1) @ coef  # (max_eta, nodes)
        hit = pred > self.crit
        eta = np.where(hit.any(0), ts[np.argmax(hit, 0)], np.inf)
        shape = Hs.shape[1:]
        return pred[self.horizon - 1].reshape(shape), eta.reshape(shape)

    def __call__(self, U, V, sigma=None, crack=None):
        exx, eyy, exy, eeq = strain_from_grid(U, V, self.step)
        valid = np.ones(U.shape, bool) if crack is None else ~ndimage.binary_dilation(crack, iterations=2)
        bg = float(np.median(eeq[valid]))
        sig = np.full(U.shape, 0.01) if sigma is None else sigma
        s_eps = np.maximum(strain_sigma(sig, self.step) * np.sqrt(2), self.eps_floor)  # sqrt(2): eeq mixes components
        excess = eeq - bg
        z = excess / s_eps
        hot = (z > self.z_thr) & (excess > self.min_excess) & valid
        self.count = np.where(hot, (self.count if self.count is not None else 0) + 1, 0)
        alarm = self.count >= self.persist
        if self.cusum:
            k = np.maximum(self.cusum_k, 3 * s_eps)
            self.S = np.maximum(0.0, (self.S if self.S is not None else 0.0) + np.where(valid, excess - k, 0.0))
            alarm = alarm | ((self.S > self.cusum_h) & valid)
        self.hist.append(np.where(valid, excess, 0.0))
        self.hist = self.hist[-self.window:]
        fc, eta = self.forecast()
        if fc is None:
            fc = excess.copy(); eta = np.full(excess.shape, np.inf)
        f_alarm = (eta <= self.horizon) & (alarm | (fc / s_eps > self.z_thr)) & valid
        lab, nreg = ndimage.label(alarm)
        regions = []
        for i in range(1, nreg + 1):
            m = lab == i
            ys, xs = np.nonzero(m)
            regions.append(dict(row=float(ys.mean()), col=float(xs.mean()), size=int(m.sum()),
                                peak_excess=float(excess[m].max())))
        return dict(z=z, excess=excess, background=bg, alarm=alarm, cusum=self.S, regions=regions, eeq=eeq,
                    forecast=fc, eta=eta, forecast_alarm=f_alarm)


def equilibrium_gap(U, V, step, nu=0.3, smooth=1.0):
    """Hooke's law check (equilibrium gap, Claire, Hild & Roux 2002): for a homogeneous, isotropic, linear-elastic
    plate in plane stress without body forces, Navier's equation gives
        lap(u) + (1 + nu) / (1 - nu) * grad(div u) = 0.
    The residual (per node, in 1/px, displacement smoothed by `smooth` nodes first) is ~0 where the material
    behaves elastically and homogeneously, and non-zero where stiffness changes (weak spot, damage) or where
    plasticity/localisation starts. Returns |residual|."""
    Us = ndimage.gaussian_filter(np.nan_to_num(U), smooth)
    Vs = ndimage.gaussian_filter(np.nan_to_num(V), smooth)
    k = (1 + nu) / (1 - nu)
    uy, ux = np.gradient(Us, step); vy, vx = np.gradient(Vs, step)
    div = ux + vy
    dy, dx = np.gradient(div, step)
    lap_u = ndimage.laplace(Us) / step ** 2
    lap_v = ndimage.laplace(Vs) / step ** 2
    return np.hypot(lap_u + k * dx, lap_v + k * dy)
