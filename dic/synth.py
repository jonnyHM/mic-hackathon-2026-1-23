"""Synthetic speckle load sequence with exact ground truth (task PDF, Section 7).

The reference speckle is rendered on a grid SS times finer than the sensor. Each deformed frame is made by
inverse-mapping every fine pixel to the reference (fixed-point iteration of x = X + U(X)), sampling the fine
reference with cubic splines and averaging SS x SS blocks (sensor pixel integration). Pixels with no
pre-image (inside an open crack) are set dark. Noise, a brightness/contrast drift and 8-bit quantisation
are added last.

Displacement model U(X, t), in sensor pixels, reference (Lagrangian) coordinates, load t in [0, 1]:
- uniform tension along x: exx = EXX_MAX * t, eyy = -NU * exx, about the image centre;
- a localisation band (inclined, width BAND_W) whose peak strain grows as ((t - 0.3)/0.7)^2 after t = 0.3,
  with lateral contraction (necking);
- a crack from the top edge, perpendicular to the load, that starts at t = CRACK_T0, grows to
  CRACK_LEN * H and opens up to CRACK_OPEN px at the mouth (square-root profile along the crack);
- rigid drift: a random walk with step DRIFT_STEP px per frame (SEM stage / beam drift).
All parameter values are our choices (ESTIMATED to be plausible, from the PDF's Appendix.3 ranges:
elastic < 0.5 %, plastic several %, locally much higher; frame-to-frame motion sub-pixel to a few px).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.special import erf


@dataclass
class SeqParams:
    H: int = 512
    W: int = 512
    n_frames: int = 41
    SS: int = 4                 # supersampling factor
    speckle_radius: float = 2.2  # px (sensor), Gaussian sigma of a dot
    speckle_density: float = 0.022  # dots per px^2 (sensor)
    EXX_MAX: float = 0.010      # 1 % uniform strain at full load
    NU: float = 0.3
    BAND_X: float = 0.62        # band centre as fraction of W
    BAND_ANGLE: float = 20.0    # degrees from vertical
    BAND_W: float = 14.0        # px
    BAND_PEAK: float = 0.08     # extra peak exx at full load (8 %)
    CRACK_X: float = 0.30
    CRACK_T0: float = 0.6
    CRACK_LEN: float = 0.40     # final length as fraction of H
    CRACK_OPEN: float = 4.0     # px at the mouth, full load
    CRACK_DECAY: float = 60.0   # px, decay of the crack-induced displacement away from the crack
    DRIFT_STEP: float = 0.15    # px per frame
    noise: float = 0.01         # Gaussian noise sigma, fraction of the 0-1 range
    gain_drift: float = 0.08    # contrast change at full load
    offset_drift: float = 0.04  # brightness change at full load
    blur_max: float = 0.0       # Gaussian blur sigma (px) reached at full load (focus drift), linear in load
    scan_wave: float = 0.0      # SEM-like row distortion: amplitude (px) of a slow sinusoidal x-shift per row
    scan_jitter: float = 0.0    # SEM-like per-row random x-shift (px, sigma), new every frame
    loss_radius: float = 0.0    # radius (px) of a patch whose pattern contrast fades (detaching pattern)
    loss_x: float = 0.7
    loss_y: float = 0.7
    loss_t0: float = 0.5        # load at which the fading starts; contrast reaches 0 at full load
    precursor: float = 0.0      # peak extra strain of a process zone at the future crack mouth, growing
                                # linearly from load CRACK_T0 - 0.25 to CRACK_T0 (localisation before the crack)
    weak_spots: tuple = ()      # ((x_frac, y_frac, sigma_px, peak_strain, t_start), ...): soft spots whose
                                # local extra strain grows linearly from t_start to full load (no crack)
    seed: int = 0
    drift: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed + 1000)
        steps = rng.normal(0, self.DRIFT_STEP, (self.n_frames, 2))
        steps[0] = 0
        self.drift = np.cumsum(steps, 0)  # (n_frames, 2): (dx, dy)


def load_of(n, p: SeqParams):
    return n / (p.n_frames - 1)


def crack_state(t, p: SeqParams):
    """(tip y in px, mouth opening in px) at load t."""
    if t <= p.CRACK_T0:
        return 0.0, 0.0
    s = (t - p.CRACK_T0) / (1 - p.CRACK_T0)
    return p.CRACK_LEN * p.H * min(1.0, 0.25 + 0.75 * s), p.CRACK_OPEN * s


def displacement(X, Y, n, p: SeqParams, drift=True):
    """Ground-truth displacement (u, v) in px at reference points (X, Y) for frame n."""
    t = load_of(n, p)
    cx, cy = p.W / 2, p.H / 2
    exx = p.EXX_MAX * t
    u = exx * (X - cx)
    v = -p.NU * exx * (Y - cy)
    # localisation band
    A = p.BAND_PEAK * max(0.0, (t - 0.3) / 0.7) ** 2
    if A > 0:
        th = np.deg2rad(p.BAND_ANGLE)
        nrm = np.cos(th) * (X - p.BAND_X * p.W) + np.sin(th) * (Y - cy)
        w = p.BAND_W
        u = u + A * w * np.sqrt(np.pi) / 2 * erf(nrm / w)
        v = v - p.NU * A * np.exp(-(nrm / w) ** 2) * (Y - cy)
    # strain concentrations: precursor process zone and weak spots
    spots = list(p.weak_spots)
    if p.precursor > 0:
        spots.append((p.CRACK_X, 0.08, 14.0, p.precursor, p.CRACK_T0 - 0.25, p.CRACK_T0))
    for sp in spots:
        x0, y0, s, peak, ts = sp[0] * p.W, sp[1] * p.H, sp[2], sp[3], sp[4]
        te = sp[5] if len(sp) > 5 else 1.0
        A = peak * float(np.clip((t - ts) / (te - ts), 0, 1))
        if A > 0:
            gw = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * s ** 2))
            u = u + A * (X - x0) * gw
            v = v - p.NU * A * (Y - y0) * gw
    # crack
    tip, open0 = crack_state(t, p)
    if open0 > 0:
        xc = p.CRACK_X * p.W
        delta = open0 * np.sqrt(np.clip(1 - Y / tip, 0, None))
        u = u + np.sign(X - xc) * delta / 2 * np.exp(-np.abs(X - xc) / p.CRACK_DECAY)
    if drift:
        u = u + p.drift[n, 0]
        v = v + p.drift[n, 1]
    return u, v


def gt_strain(X, Y, n, p: SeqParams, h=0.25):
    """Small-strain tensor by central differences of the analytic field (step h px)."""
    up, _ = displacement(X + h, Y, n, p); um, _ = displacement(X - h, Y, n, p)
    _, vp = displacement(X, Y + h, n, p); _, vm = displacement(X, Y - h, n, p)
    uyp, _ = displacement(X, Y + h, n, p); uym, _ = displacement(X, Y - h, n, p)
    _, vxp = displacement(X + h, Y, n, p); _, vxm = displacement(X - h, Y, n, p)
    exx = (up - um) / (2 * h)
    eyy = (vp - vm) / (2 * h)
    exy = 0.5 * ((uyp - uym) / (2 * h) + (vxp - vxm) / (2 * h))
    return exx, eyy, exy


def near_crack(X, Y, n, p: SeqParams, halfwidth):
    """True where a square of half-width `halfwidth` around (X, Y) touches the open crack."""
    tip, open0 = crack_state(load_of(n, p), p)
    if open0 <= 0:
        return np.zeros(np.shape(X), bool)
    xc = p.CRACK_X * p.W
    return (np.abs(X - xc) <= halfwidth + open0 / 2) & (Y - halfwidth <= tip)


def make_reference(p: SeqParams):
    """Fine-grid speckle (values ~0-1) of shape (H*SS, W*SS)."""
    rng = np.random.default_rng(p.seed)
    S = p.SS
    Hf, Wf = p.H * S, p.W * S
    # margin so warped frames never sample outside the pattern: 12 px, or more when the material moves further
    # (T10, 15 % strain: up to 43 px; 2026-12-16 fix of the edge wedges). Unchanged (12 px) for every other case.
    yy, xx = np.mgrid[0:p.H:8, 0:p.W:8].astype(float)
    umax = max(float(np.abs(np.stack(displacement(xx, yy, n, p))).max()) for n in range(p.n_frames))
    pad = (12 if umax < 12 else int(np.ceil(umax)) + 12) * S
    n_dots = int(p.speckle_density * (p.H + 2 * pad / S) * (p.W + 2 * pad / S))
    img = np.zeros((Hf + 2 * pad, Wf + 2 * pad), np.float32)
    ys = rng.integers(0, img.shape[0], n_dots)
    xs = rng.integers(0, img.shape[1], n_dots)
    amp = rng.uniform(0.6, 1.0, n_dots).astype(np.float32)
    np.add.at(img, (ys, xs), amp)
    img = ndimage.gaussian_filter(img, p.speckle_radius * S)
    img /= img.max() * 0.25
    img = np.tanh(img)  # saturating dots, high contrast
    return img, pad


def render_frame(ref_fine, pad, n, p: SeqParams, rng):
    S = p.SS
    Hf, Wf = p.H * S, p.W * S
    # fine-pixel centres in sensor coordinates
    yf, xf = np.meshgrid((np.arange(Hf) + 0.5) / S - 0.5, (np.arange(Wf) + 0.5) / S - 0.5, indexing="ij")
    if p.scan_wave or p.scan_jitter:  # the sensor row at y shows material that sits at x - s(y)
        srng = np.random.default_rng(p.seed * 7919 + n)
        rows = np.arange(p.H)
        sh = p.scan_wave * np.sin(2 * np.pi * 1.5 * rows / p.H + srng.uniform(0, 2 * np.pi)) \
            + srng.normal(0, p.scan_jitter, p.H)
        xf = xf - np.repeat(sh, S)[:, None]
    X, Y = xf.copy(), yf.copy()
    for _ in range(12):
        u, v = displacement(X, Y, n, p)
        X, Y = xf - u, yf - v
    u, v = displacement(X, Y, n, p)
    gap = np.hypot(X + u - xf, Y + v - yf) > 0.05
    if crack_state(load_of(n, p), p)[1] <= 0:  # no open crack: nothing is a gap (non-converged pixels were drawn dark)
        gap[:] = False
    coords = np.array([(Y + 0.5) * S - 0.5 + pad, (X + 0.5) * S - 0.5 + pad])
    fine = ndimage.map_coordinates(ref_fine, coords, order=3, mode="nearest").astype(np.float32)
    t = load_of(n, p)
    if p.loss_radius > 0 and t > p.loss_t0:  # pattern contrast fades inside a patch attached to the material
        k = (t - p.loss_t0) / (1 - p.loss_t0)
        dist = np.hypot(X - p.loss_x * p.W, Y - p.loss_y * p.H)
        w = k * np.clip((p.loss_radius - dist) / 6.0 + 0.5, 0, 1)
        fine = fine * (1 - w) + float(ref_fine.mean()) * w
    fine[gap] = 0.02  # crack opening appears dark
    img = fine.reshape(p.H, S, p.W, S).mean((1, 3))
    if p.blur_max > 0:
        img = ndimage.gaussian_filter(img, p.blur_max * t) if t > 0 else img
    img = (1 + p.gain_drift * t) * img * 0.85 + 0.05 + p.offset_drift * t
    img = img + rng.normal(0, p.noise, img.shape)
    return np.clip(np.round(img * 255), 0, 255).astype(np.uint8)


def make_sequence(p: SeqParams | None = None, verbose=False):
    """Returns frames (n_frames, H, W) uint8. Frame 0 is the unloaded reference."""
    p = p or SeqParams()
    ref_fine, pad = make_reference(p)
    rng = np.random.default_rng(p.seed + 1)
    frames = []
    for n in range(p.n_frames):
        frames.append(render_frame(ref_fine, pad, n, p, rng))
        if verbose:
            print(f"frame {n}", end="\r")
    return np.stack(frames), p


def params_for(seed: int) -> SeqParams:
    """Seed 0 = test sequence. Other seeds = calibration sequences with a different speckle, drift, band
    position/angle and crack position/onset, so calibration never sees the test geometry."""
    if seed == 0:
        return SeqParams(seed=0)
    rng = np.random.default_rng(seed + 500)
    return SeqParams(seed=seed, BAND_X=float(rng.uniform(0.35, 0.45)), BAND_ANGLE=float(rng.uniform(-25, -10)),
                     BAND_W=float(rng.uniform(10, 18)), CRACK_X=float(rng.uniform(0.7, 0.8)),
                     CRACK_T0=float(rng.uniform(0.45, 0.6)))
