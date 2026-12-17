"""Task-facing interface (task PDF Sections 4-5): one call per new image, all requested outputs.

    live = LiveDIC(reference_image, roi_mask=None, pixel_size_um=0.5, mode="reference")
    out = live(current_image)          # dict, see LiveDIC.__call__

Inputs: reference image, current image, ROI (binary image, pixels), pixel size (um/px), previous result
(kept internally; can also be passed as `previous=(U, V)` on the first call to resume a test), mode
"reference" (n vs 0), "incremental" (n vs n-1, accumulated; re-references every `rereference` frames) or "auto"
(reference mode until the image has moved away from the reference, then a new reference at the current image:
triggered when the median equivalent strain since the reference exceeds `auto_strain` (default 5 %,
the limit above which the README advises incremental mode) or the median correlation (ZNCC) of the measured
subsets (crack-flagged ones excluded) drops more than `auto_zncc_drop` (default 0.05) below its value on the first image after the reference).
Outputs per frame: u, v in px and um, exx, eyy, exy, principal strains e1 >= e2, von Mises equivalent strain,
confidence 0-1, crack flag, early-warning z-score/alarm/regions, runtime in ms, subsets correlated.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

from .adaptive import AdaptiveConfig, AdaptiveGPDIC
from .fields import Grid, green_lagrange_from_grid, scan_row_offsets, strain_from_grid
from .warning import EarlyWarning


def principal(exx, eyy, exy):
    c = (exx + eyy) / 2
    r = np.sqrt(((exx - eyy) / 2) ** 2 + exy ** 2)
    return c + r, c - r


class LiveDIC:
    def __init__(self, ref, roi_mask=None, pixel_size_um=1.0, mode="reference", step=8, margin=28,
                 cfg: AdaptiveConfig | None = None, rereference=10, previous=None, watch_suspects=True,
                 smooth=0.0, scan_correct=True, auto_strain=0.05, auto_zncc_drop=0.05):
        self.smooth, self.scan_correct = smooth, scan_correct  # pre-smoothing sigma (px); SEM row-shift correction
        ref = self._pre(ref)
        H, W = ref.shape
        self.grid = Grid(H=H, W=W, step=step, margin=margin)
        g = self.grid
        self.roi = np.ones(g.shape, bool) if roi_mask is None else roi_mask[g.Y, g.X].astype(bool)
        self.px = pixel_size_um
        self.mode, self.rereference, self.cfg = mode, rereference, cfg or AdaptiveConfig()
        self.ref0 = ref
        self.watch_suspects = watch_suspects
        self.engine = AdaptiveGPDIC(ref, g, self.cfg, roi=self.roi)
        if previous is not None:
            self.engine.hist = [tuple(np.nan_to_num(a) for a in previous)]
        self.base = (np.zeros(g.shape), np.zeros(g.shape))  # accumulated field at the last re-reference
        self.k = 0
        self.auto_strain, self.auto_zncc_drop = auto_strain, auto_zncc_drop
        self.z0 = None  # median ZNCC on the first image after the (last) reference
        self.rereferenced_at = []  # image indices (1-based calls) at which auto mode took a new reference
        self.warn = EarlyWarning(step)

    def _accumulate(self, Uinc, Vinc):
        """u_total(X) = u_base(X) + u_inc(X + u_base(X)), increment sampled at the displaced node positions."""
        g = self.grid
        Ub, Vb = self.base
        r = (g.Y + Vb - g.ys[0]) / g.step
        c = (g.X + Ub - g.xs[0]) / g.step
        ui = ndimage.map_coordinates(Uinc, [r, c], order=1, mode="nearest")
        vi = ndimage.map_coordinates(Vinc, [r, c], order=1, mode="nearest")
        return Ub + ui, Vb + vi

    def _pre(self, img):
        img = np.asarray(img, dtype=np.float32)
        return ndimage.gaussian_filter(img, self.smooth) if self.smooth else img

    def __call__(self, cur):
        t0 = time.perf_counter()
        cur = self._pre(cur)
        r = self.engine(cur)
        self.last_stages = r["stages"]
        U, V = r["U"], r["V"]
        if self.scan_correct:  # SEM row shifts (dic.fields.scan_row_offsets); sigma widened as in ScanCorrected
            du, dv = scan_row_offsets(U), scan_row_offsets(V)
            U, V = U - du[:, None], V - dv[:, None]
            extra = 0.5 * float(np.sqrt(np.mean(du ** 2 + dv ** 2)))
            r["sigma"] = np.sqrt(r["sigma"] ** 2 + extra ** 2)
            r["conf"] = np.where(r["conf"] > 0, 1 - np.exp(-0.05 ** 2 / (2 * r["sigma"] ** 2)), 0.0)
        if self.mode == "auto":
            self.k += 1
            Ur, Vr = U, V  # field relative to the current reference
            U, V = self._accumulate(Ur, Vr)
            zm = r["zncc"][r["measured"] & self.roi & ~r["crack"]]  # a crack is not a reason to re-reference
            zmed = float(np.nanmedian(zm)) if zm.size else np.nan
            if self.z0 is None:
                self.z0 = zmed
            e_ref = strain_from_grid(Ur, Vr, self.grid.step)[3][self.roi]
            far = np.nanmedian(e_ref) > self.auto_strain  # the whole field has deformed, not one band
            decorrelated = np.isfinite(zmed) and self.z0 - zmed > self.auto_zncc_drop
            if far or decorrelated:
                self.base = (U.copy(), V.copy())
                self.engine = AdaptiveGPDIC(cur, self.grid, self.cfg, roi=self.roi)
                self.engine.hist = []
                self.z0 = None
                self.rereferenced_at.append(self.k)
        elif self.mode == "incremental":
            U, V = self._accumulate(U, V)
            self.k += 1
            if self.k % self.rereference == 0:  # new reference = current image
                self.base = (U.copy(), V.copy())
                self.engine = AdaptiveGPDIC(cur, self.grid, self.cfg, roi=self.roi)
                self.engine.hist = []  # (first frame after a re-reference is fully correlated)
        exx, eyy, exy, eeq = strain_from_grid(U, V, self.grid.step)
        e1, e2 = principal(exx, eyy, exy)
        Exx, Eyy, Exy = green_lagrange_from_grid(U, V, self.grid.step)  # large-deformation strain
        w = self.warn(U, V, r["sigma"], r["crack"])
        if self.watch_suspects:  # feedback: measure next frame where the warning statistic is building up, so the
            # strain there has the small measured sigma instead of the larger GP sigma (capped at 10 % of nodes)
            sus = ((w["cusum"] > 0) if w.get("cusum") is not None else np.zeros(U.shape, bool)) | (w["z"] > 2)
            if sus.sum() > 0.1 * sus.size:
                sus &= w["excess"] >= np.sort(w["excess"][sus])[::-1][int(0.1 * sus.size) - 1]
            self.engine.watch = ndimage.binary_dilation(sus, iterations=1) & self.roi
        ms = (time.perf_counter() - t0) * 1e3
        mask = lambda a: np.where(self.roi, a, np.nan)  # noqa: E731
        return dict(u_px=mask(U), v_px=mask(V), u_um=mask(U * self.px), v_um=mask(V * self.px),
                    exx=mask(exx), eyy=mask(eyy), exy=mask(exy), e1=mask(e1), e2=mask(e2), eeq=mask(eeq),
                    Exx_GL=mask(Exx), Eyy_GL=mask(Eyy), Exy_GL=mask(Exy),
                    confidence=mask(r["conf"]), crack=r["crack"] & self.roi, measured=r["measured"],
                    warning_z=mask(w["z"]), warning=w["alarm"] & self.roi, warning_regions=w["regions"],
                    forecast_excess=mask(w["forecast"]), eta_frames=mask(w["eta"]),
                    forecast_warning=w["forecast_alarm"] & self.roi,
                    runtime_ms=ms, n_subsets=r["n_subsets"], grid_x=self.grid.xs, grid_y=self.grid.ys,
                    rereferenced=bool(self.rereferenced_at and self.rereferenced_at[-1] == self.k))
