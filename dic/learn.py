"""The trained AI path of the task PDF (Figure 1): image pair -> network -> whole field + per-pixel confidence,
then a short classical refinement only where the network is unsure.

Network input (fully convolutional, any image size):
  I0, In warped back to I0 by the DIS optical flow, |difference|, and the DIS flow itself (4 + 2 channels).
Network output: residual displacement (2) to add to the DIS flow, and log-variance (2) per pixel.
Training loss: Gaussian negative log-likelihood (heteroscedastic regression), so the variance head learns
where the network is wrong; the variance is then rescaled on held-out data (split conformal).

Training data are synthetic pairs with exact ground truth (task PDF Section 7): random speckle (dot size and
density drawn per sample) or textures cut from real reference images (the SEM microstructure), warped by random
fields that mix uniform strain, rotation, smooth random bumps, bands and crack-like jumps, plus noise,
blur and brightness/contrast changes. Seeds used here are disjoint from the test set (>= 100) and from the
tuning/calibration sequences (0, 1).
"""
from __future__ import annotations
import os

import time

import cv2
import numpy as np
from scipy import ndimage
from scipy.special import erf

PATCH = 96
LARGE_STRAIN_MAX = 0.15  # max |normal strain| of the large-strain pairs (share set by train_aidic.py --large-strain)


# ----------------------------------------------------------------------------------------------- data
def random_field(rng, n, S, return_crack=False):
    """Displacement (u, v) in px on an n x n grid (pixel units, origin at the centre).
    With return_crack=True also returns (th, x0, y0, jump) of the crack-like jump, or None."""
    crack = None
    y, x = np.mgrid[0:n, 0:n].astype(float) - n / 2
    e = rng.uniform(-0.03, 0.03, 4)
    p_large = float(os.environ.get("AIDIC_LARGE_STRAIN", "0"))
    if p_large and rng.random() < p_large:  # large normal strain (tension/compression + Poisson)
        ex = rng.uniform(-LARGE_STRAIN_MAX, LARGE_STRAIN_MAX); nu = rng.uniform(0.2, 0.5)
        e[0] += ex; e[3] += -nu * ex
    u = e[0] * x + e[1] * y
    v = e[2] * x + e[3] * y
    u += rng.uniform(-3, 3); v += rng.uniform(-3, 3)
    for _ in range(rng.integers(0, 4)):  # smooth bumps
        cx, cy, s = rng.uniform(-n / 2, n / 2, 2).tolist() + [rng.uniform(6, 40)]
        g = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2))
        u += rng.normal(0, 0.6) * g; v += rng.normal(0, 0.6) * g
    if rng.random() < 0.4:  # band
        th = rng.uniform(0, np.pi); w = rng.uniform(5, 20); A = rng.uniform(0.01, 0.15)
        nrm = np.cos(th) * (x - rng.uniform(-n / 3, n / 3)) + np.sin(th) * y
        sh = A * w * np.sqrt(np.pi) / 2 * erf(nrm / w)
        d = rng.uniform(0, 2 * np.pi)
        u += sh * np.cos(d); v += sh * np.sin(d)
    if rng.random() < 0.25:  # crack-like jump along a line through the patch
        th = rng.uniform(0, np.pi)
        x0c, y0c = rng.uniform(-n / 4, n / 4), rng.uniform(-n / 4, n / 4)
        nrm = np.cos(th) * (x - x0c) + np.sin(th) * (y - y0c)
        jump = rng.uniform(0.2, 3.0)
        side = np.sign(nrm)
        u += side * jump / 2 * np.cos(th); v += side * jump / 2 * np.sin(th)
        crack = (th, x0c + n / 2, y0c + n / 2, jump)
    return (u, v, crack) if return_crack else (u, v)


def speckle(rng, n, S=2):
    r = rng.uniform(1.0, 3.8); dens = rng.uniform(0.6, 1.6) * 0.1 / r ** 2
    m = n * S
    img = np.zeros((m, m), np.float32)
    k = rng.poisson(dens * n * n)
    img[rng.integers(0, m, k), rng.integers(0, m, k)] = rng.uniform(0.5, 1, k)
    img = ndimage.gaussian_filter(img, r * S)
    img = np.tanh(img / (img.max() * rng.uniform(0.15, 0.4) + 1e-9))
    return img


def texture(rng, textures, n, S=2):
    T = textures[rng.integers(len(textures))]
    y0 = rng.integers(0, T.shape[0] - n); x0 = rng.integers(0, T.shape[1] - n)
    t = T[y0:y0 + n, x0:x0 + n].astype(np.float32) / 255.0
    return cv2.resize(t, (n * S, n * S), interpolation=cv2.INTER_CUBIC)


def make_pair(rng, textures=None, n=PATCH, pad=16, crack_gap=False, sem_aug=False):
    """One training pair (I0, In) of size n, ground truth (u, v) at I0 pixels.
    crack_gap=True draws the opened crack as a dark gap in In (as in dic/synth.py), so the network sees
    what a real opened crack looks like instead of a pure displacement jump."""
    S = 2
    N = n + 2 * pad
    src = texture(rng, textures, N, S) if (textures and rng.random() < 0.5) else speckle(rng, N, S)
    u, v, crack = random_field(rng, N, S, return_crack=True)
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    # I0 = src sampled at identity; In(x) = src(X) with x = X + u(X), inverse by fixed point
    X, Y = xx.copy(), yy.copy()
    for _ in range(8):
        ui = ndimage.map_coordinates(u, [Y, X], order=1, mode="nearest")
        vi = ndimage.map_coordinates(v, [Y, X], order=1, mode="nearest")
        X, Y = xx - ui, yy - vi
    def samp(Xs, Ys):
        return ndimage.map_coordinates(src, [(Ys + 0.5) * S - 0.5, (Xs + 0.5) * S - 0.5], order=3, mode="reflect")
    I0 = samp(xx, yy); In = samp(X, Y)
    if crack_gap and crack is not None:
        th, xc, yc, jump = crack
        # in current coordinates the two faces sit at nrm = -jump/2 and +jump/2 around the original line
        nc = np.cos(th) * (xx - xc) + np.sin(th) * (yy - yc)
        inside = np.clip(jump / 2 + 0.5 - np.abs(nc), 0, 1)  # 1 inside the gap, linear edge over 1 px
        In = In * (1 - inside) + rng.uniform(0.0, 0.15) * inside
    if rng.random() < 0.3:
        In = ndimage.gaussian_filter(In, rng.uniform(0.3, 1.2))
    In = In * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)
    if sem_aug and rng.random() < 0.3:  # SEM scan distortion: smooth row-wise x shift of the current image
        rows = np.arange(N, dtype=float)
        sh = rng.uniform(0, 0.4) * np.sin(2 * np.pi * rows / rng.uniform(20, 120) + rng.uniform(0, 6.3)) \
            + rng.normal(0, rng.uniform(0, 0.1), N)
        In = np.stack([ndimage.shift(In[i], sh[i], order=1, mode="nearest") for i in range(N)])
    # pixel noise; with sem_aug up to 0.08 (real 2500x reference: 18.9 grey levels = 0.074)
    sig = rng.uniform(0.003, 0.08 if sem_aug else 0.03)
    I0 = I0 + rng.normal(0, sig * (rng.uniform(0.6, 1.6) if sem_aug else 1), I0.shape)
    In = In + rng.normal(0, sig, In.shape)
    q = lambda a: np.clip(np.round(a * 255), 0, 255).astype(np.uint8)  # noqa: E731
    s = slice(pad, pad + n)
    return q(I0[s, s]), q(In[s, s]), u[s, s].astype(np.float32), v[s, s].astype(np.float32)


_DIS = None


def dis_flow(I0, In, init=None):
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _DIS.calc(I0, In, None if init is None else init.copy())


def features(I0, In, flow):
    """Network input (C, H, W) float32."""
    H, W = I0.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    warped = cv2.remap(In.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REFLECT)
    a = I0.astype(np.float32); a = (a - a.mean()) / (a.std() + 1e-6)
    b = (warped - warped.mean()) / (warped.std() + 1e-6)
    f = flow - np.median(flow.reshape(-1, 2), 0)
    return np.stack([a, b, a - b, np.abs(a - b), f[..., 0], f[..., 1]]).astype(np.float32)


def make_dataset(n_samples, seed, textures=None, crack_gap=False, sem_aug=False):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for _ in range(n_samples):
        I0, In, u, v = make_pair(rng, textures, crack_gap=crack_gap, sem_aug=sem_aug)
        fl = dis_flow(I0, In)
        X.append(features(I0, In, fl))
        Y.append(np.stack([u - fl[..., 0], v - fl[..., 1]]))
    return np.stack(X).astype(np.float16), np.stack(Y).astype(np.float32)


# ----------------------------------------------------------------------------------------------- model
def build_model(c=24):
    import torch
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GELU())

    class Net(nn.Module):
        """3-level U-Net. Output: residual flow (2) and log-variance (2)."""

        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3 = block(6, c), block(c, 2 * c), block(2 * c, 4 * c)
            self.d2, self.d1 = block(6 * c, 2 * c), block(3 * c, c)
            self.out = nn.Conv2d(c, 4, 1)
            self.pool = nn.AvgPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        def forward(self, x):
            a = self.e1(x); b = self.e2(self.pool(a)); z = self.e3(self.pool(b))
            y = self.d2(torch.cat([self.up(z), b], 1))
            y = self.d1(torch.cat([self.up(y), a], 1))
            o = self.out(y)
            return o[:, :2], o[:, 2:].clamp(-12, 4)

    return Net()


class AIDIC:
    """Inference: DIS flow -> network residual + log-variance -> calibrated sigma -> IC-GN refinement on the
    nodes with the largest sigma (a share `refine` of the nodes, or those with sigma > sigma_max)."""

    def __init__(self, ref, grid, model, sigma_scale=1.0, refine=0.0, sigma_max=None, M=15):
        import torch
        from .icgn import Reference
        self.torch = torch
        self.ref, self.grid, self.model = ref, grid, model.eval()
        self.sigma_scale, self.refine, self.sigma_max, self.M = sigma_scale, refine, sigma_max, M
        self.prev = None
        if refine or sigma_max:
            self.R = Reference(ref)
            self.R.precompute(grid.centres, M)

    def __call__(self, cur):
        from .icgn import icgn, prepare_current
        torch = self.torch
        g = self.grid
        t0 = time.perf_counter()
        fl = dis_flow(self.ref, cur, self.prev)
        self.prev = fl
        H, W = cur.shape
        x = torch.from_numpy(features(self.ref, cur, fl))[None]
        ph, pw = (-H) % 4, (-W) % 4
        if ph or pw:
            x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        with torch.no_grad():
            d, lv = self.model(x)
        d = d[0, :, :H, :W].numpy(); lv = lv[0, :, :H, :W].numpy()
        Uf = fl[..., 0] + d[0]; Vf = fl[..., 1] + d[1]
        sig_px = np.sqrt(np.exp(lv).sum(0)) * self.sigma_scale  # radial sigma per pixel
        # node values: average over a small window (the node's neighbourhood), like a subset would
        k = 9
        U = cv2.blur(Uf, (k, k))[g.Y, g.X].astype(float); V = cv2.blur(Vf, (k, k))[g.Y, g.X].astype(float)
        sig = cv2.blur(sig_px, (k, k))[g.Y, g.X].astype(float) / np.sqrt(2)  # per-component sigma
        measured = np.zeros(g.shape, bool); z = np.full(g.shape, np.nan); n_ref = 0; its = 0
        sel = np.zeros(g.shape, bool)
        if self.refine:
            n = int(self.refine * g.n)
            sel.flat[np.argsort(sig, axis=None)[::-1][:n]] = True
        if self.sigma_max:
            sel |= sig > self.sigma_max
        if sel.any():
            gc = prepare_current(cur)
            ids = np.where(sel.ravel())[0]
            p0 = np.zeros((len(ids), 6)); p0[:, 0] = U.ravel()[ids]; p0[:, 3] = V.ravel()[ids]
            p, zz, it, _ = icgn(self.R, gc, g.centres[ids], p0, self.M, ids=ids)
            U.flat[ids] = p[:, 0]; V.flat[ids] = p[:, 3]; z.flat[ids] = zz
            measured.flat[ids] = True; n_ref = len(ids); its = int(it.sum())
            sig[sel] = 0.012
        ms = (time.perf_counter() - t0) * 1e3
        tau = 0.05
        conf = 1 - np.exp(-tau ** 2 / (2 * sig ** 2))
        crack = measured & (np.nan_to_num(z, nan=1.0) < 0.95)
        conf[crack] = 0.0
        return dict(U=U, V=V, zncc=z, ms=ms, n_subsets=n_ref, iters=its, measured=measured, sigma=sig,
                    conf=conf, crack=crack, sigma_px=sig_px)
