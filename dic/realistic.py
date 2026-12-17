"""SEM-like synthetic sequences whose texture matches the statistics of real images, with exact ground truth.

Texture: Gaussian random field with the (smoothed) 2-D amplitude spectrum of a real image and random phases, so
orientation and feature size of the real texture (e.g. the cross-hatched lamellae of the 1000x example) are kept
but no real content is copied. The rendered reference is then mapped to the real grey-level histogram (one
monotone look-up table, applied to every frame). Deformation, crack, band, weak spots and SEM row distortion come
from dic.synth (same analytic ground truth as the test set); noise is added per frame.

Only summary statistics are stored (`spectrum_stats`): a 128 x 128 smoothed amplitude spectrum and 256 histogram
quantiles. The real images themselves are never needed after that.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .synth import SeqParams, displacement, load_of


def spectrum_stats(img, n=1024, out=128):
    """Smoothed amplitude spectrum (out x out, cycles per pixel on [-0.5, 0.5)) and grey-level quantiles."""
    img = np.asarray(img, float)
    H, W = img.shape
    c = img[H // 2 - n // 2:H // 2 + n // 2, W // 2 - n // 2:W // 2 + n // 2]
    c = (c - c.mean()) * np.outer(np.hanning(c.shape[0]), np.hanning(c.shape[1]))
    A = np.fft.fftshift(np.abs(np.fft.fft2(c)))
    A = ndimage.gaussian_filter(A, 3)  # removes phase-related fine structure of the specific image
    A = ndimage.zoom(A, out / A.shape[0], order=1)
    q = np.quantile(img, np.linspace(0, 1, 256))
    return dict(amp=A.astype(np.float32), quantiles=q.astype(np.float32))


def texture(stats, shape, S=2, seed=0):
    """Random-phase texture on a fine grid (shape * S) with the given amplitude spectrum (defined per coarse px)."""
    rng = np.random.default_rng(seed)
    Hf, Wf = shape[0] * S, shape[1] * S
    amp = stats["amp"]
    m = amp.shape[0]
    fy = np.fft.fftfreq(Hf) * S  # cycles per coarse pixel
    fx = np.fft.fftfreq(Wf) * S
    # sample the stored spectrum (index = (f + 0.5) * m); beyond coarse Nyquist use 0 (no detail finer than a pixel)
    iy = np.clip((fy + 0.5) * m, 0, m - 1)
    ix = np.clip((fx + 0.5) * m, 0, m - 1)
    out = np.zeros((Hf, Wf), np.complex64)
    noise = np.fft.fft2(rng.standard_normal((Hf, Wf)).astype(np.float32))
    for r0 in range(0, Hf, 512):  # rows in blocks to limit memory
        rr = slice(r0, min(r0 + 512, Hf))
        Y, X = np.meshgrid(iy[rr], ix, indexing="ij")
        a = ndimage.map_coordinates(amp, [Y, X], order=1)
        inside = (np.abs(fy[rr])[:, None] <= 0.5) & (np.abs(fx)[None, :] <= 0.5)
        out[rr] = noise[rr] * (a * inside)
    t = np.real(np.fft.ifft2(out)).astype(np.float32)
    return (t - t.mean()) / t.std()


def render(tex, pad, n, p: SeqParams, S=2):
    """One frame (float, coarse pixels, before intensity mapping and noise); like dic.synth.render_frame."""
    Hf, Wf = p.H * S, p.W * S
    out = np.empty((p.H, p.W), np.float32)
    srng = np.random.default_rng(p.seed * 7919 + n)
    sh = p.scan_wave * np.sin(2 * np.pi * 1.5 * np.arange(p.H) / p.H + srng.uniform(0, 2 * np.pi)) \
        + srng.normal(0, p.scan_jitter, p.H)
    for r0 in range(0, p.H, 256):  # blocks of coarse rows
        r1 = min(r0 + 256, p.H)
        yf, xf = np.meshgrid((np.arange(r0 * S, r1 * S) + 0.5) / S - 0.5, (np.arange(Wf) + 0.5) / S - 0.5, indexing="ij")
        xf = xf - np.repeat(sh[r0:r1], S)[:, None]
        X, Y = xf.copy(), yf.copy()
        for _ in range(10):
            u, v = displacement(X, Y, n, p)
            X, Y = xf - u, yf - v
        u, v = displacement(X, Y, n, p)
        gap = np.hypot(X + u - xf, Y + v - yf) > 0.05
        fine = ndimage.map_coordinates(tex, [(Y + 0.5) * S - 0.5 + pad, (X + 0.5) * S - 0.5 + pad], order=3,
                                       mode="mirror").astype(np.float32)
        fine[gap] = -3.0  # open crack: dark
        out[r0:r1] = fine.reshape(r1 - r0, S, p.W, S).mean((1, 3))
    return out


def make_realistic(stats, p: SeqParams, noise_ref, noise_cur=None, S=2, verbose=True):
    """Frames uint8 (n_frames, H, W). noise_ref / noise_cur: Gaussian sigma in grey levels for frame 0 / others."""
    pad = 24 * S
    tex = texture(stats, (p.H + 2 * pad // S, p.W + 2 * pad // S), S, p.seed)
    rng = np.random.default_rng(p.seed + 1)
    q = stats["quantiles"]
    frames, lut_x = [], None
    for n in range(p.n_frames):
        f = render(tex, pad, n, p, S)
        if lut_x is None:  # histogram mapping fixed by the reference frame
            lut_x = np.quantile(f, np.linspace(0, 1, 256))
        g = np.interp(f, lut_x, q)
        t = load_of(n, p)
        g = g * (1 + p.gain_drift * t) + 255 * p.offset_drift * t
        g = g + rng.normal(0, noise_ref if n == 0 else (noise_cur if noise_cur is not None else noise_ref), g.shape)
        frames.append(np.clip(np.round(g), 0, 255).astype(np.uint8))
        if verbose:
            print(f"frame {n} done", flush=True)
    return np.stack(frames)
