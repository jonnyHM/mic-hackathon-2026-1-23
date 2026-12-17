"""Adaptive GP-DIC: correlate only the subsets the field needs, carrying a GP across the frames of a test.

Per frame n (frame 1 is correlated in full, as a classical run would):
1. Prior. Previous reconstruction plus the previous increment (constant-rate load), shifted by the rigid
   inter-frame drift from phase correlation. After stage 1 the increment's scale and a rigid offset are
   re-fitted to the measured nodes by least squares (a 3-parameter Kalman-style predict/update).
2. Stage 1. IC-GN, warm-started from the prior, on a coarse lattice (every `coarse`-th node) plus every node
   that was critical in the last frame and its neighbours.
3. GP. A zero-mean GP (squared-exponential kernel, length scale picked per frame by marginal likelihood)
   models measured - prior. Its posterior std says where the prediction is unsure.
4. Stages 2..k. Add the nodes with the largest acquisition = GP std x (1 + beta * strain-gradient of the
   prior), with a one-node exclusion radius, refit, repeat until the max std < tol or the budget is spent.
   Nodes with a high prior strain gradient use a smaller subset (affine subsets under-match a narrow band).
5. Fallback. Nodes with ZNCC below z_crit (calibrated on another sequence) are critical: every node within
   `fallback_r` nodes is correlated with an integer ZNCC search + IC-GN (= full DIC there) and kept out of
   the GP. Nodes below z_crack are flagged as cracks (confidence 0).
6. Output. Measured values where measured, prior + GP mean elsewhere; strain from the same plane fit as the
   baselines; confidence = P(|error| < tau) from calibrated per-node sigmas.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .fields import Grid, strain_from_grid
from .icgn import Reference, global_shift, icgn, integer_search, prepare_current


@dataclass
class AdaptiveConfig:
    coarse: int = 4             # stage-1 lattice: every 4th node (32 px at an 8 px grid)
    budget: float = 0.10        # exploratory nodes per frame (GP-variance stages), as a fraction of all nodes,
                                # on top of stage 1 (lattice + moving + critical nodes) and the fallback
    stage_fracs: tuple = (0.5, 0.5)  # of the exploratory budget, after stage 1
    ls_every: int = 5           # re-select the kernel by marginal likelihood every k frames
    tol: float = 0.0            # px; stop adding nodes when max GP std (calibrated) falls below
    beta: float = 3.0           # weight of the strain-gradient term in the acquisition
    M: int = 15                 # normal subset half-width (31 px, same as full DIC)
    M_small: int = 8            # subset half-width in high-gradient / critical regions (17 px)
    grad_small: float = 0.002   # strain gradient (1/px) above which the small subset is used
    z_crit: float = 0.985       # ZNCC below this -> critical -> local full DIC
    z_crack: float = 0.95       # ZNCC below this -> crack flag
    fallback_r: int = 2         # nodes
    # kernel candidates (short ls px, long ls px, variance share of the short part), chosen per frame by
    # marginal likelihood: a sum of a short and a long SE kernel lets the narrow band and the smooth
    # background share one model
    lengthscales: tuple = tuple((s, 64.0, w) for s in (12.0, 20.0) for w in (0.0, 0.05, 0.2, 0.5)) + ((32.0, 64.0, 0.5),)
    noise: float = 0.01         # px, IC-GN noise floor used as GP nugget
    sigma_scale: float = 1.0    # conformal factor on GP std (set by calibration)
    meas_sigma: tuple = ((0.0, 0.5), (0.95, 0.05), (0.985, 0.012))  # (zncc_lo, sigma px); set by calibration
    meas_model: str = "table"   # "table": sigma from the ZNCC bins above; "noise": noise-propagation model (below)
    meas_kappa: float = 1.0     # scale of the noise model (set by calibration)
    adapt_subset: bool = True
    adaptive_placement: bool = True  # False = add nodes on a uniform lattice instead (ablation)
    radius: int = 8
    act_thr: float = 0.02       # px; non-affine part of the last increment above which a node is re-measured
    act_k: float = 4.0          # noise-adaptive act threshold: max(act_thr, act_k x robust sigma of increments); 0 = off
    act_cap: float = 1.0        # max share of all nodes for those nodes (1.0 = no cap)
    flow: str = "none"          # OpenCV DIS optical flow: "none"; "first" = flow prior instead of full DIC on
                                # the first frame (also the single-pair mode); "always" = also re-correlate,
                                # every frame, nodes where the flow disagrees with the temporal prior
    raw_start: bool = False     # with flow: where the flow is rough (> rough_thr), start IC-GN from the raw (unsmoothed)
                                # flow at the node instead of the box-smoothed prior (sharp bands, cracks, large jumps)
    flow_prior: bool = False    # with flow: the DIS field (not the previous result) is the prior; robust to large load steps
    flow_thr: float = 0.08      # px; flow-vs-prior disagreement (after removing the median) that triggers a node
    rough_thr: float = 0.15     # px; local std of the raw flow in a subset window that triggers a node
    ai_sigma_thr: float = 0.03  # px; learned-prior sigma above which a node is correlated in stage 1
    gp_max: int = 700           # max GP training nodes
    velocity: bool = False      # constant-rate increment in the prior (True was unstable: errors at
                                # unmeasured nodes grow like a 2nd-order recurrence, MEASURED on seed 0)


class GP:
    """Exact GP regression for 2 outputs sharing one SE kernel, on top of an affine trend (a uniform strain
    increment is then captured exactly instead of being interpolated by the stationary kernel)."""

    def __init__(self, Xtr, Ytr, ls, noise, sf2=None):
        """ls = (short length scale, long length scale, share of the variance in the short component)."""
        self.c0 = Xtr.mean(0)
        B = np.c_[np.ones(len(Xtr)), Xtr - self.c0]
        self.beta = np.linalg.lstsq(B, Ytr, rcond=None)[0]
        Ytr = Ytr - B @ self.beta
        self.Xtr, self.ls = Xtr, ls
        self.sf2 = sf2 if sf2 is not None else max(float((Ytr ** 2).mean()), noise ** 2)
        K = self._k(Xtr, Xtr) + noise ** 2 * np.eye(len(Xtr))
        self.cf = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.cf, Ytr)
        L = self.cf[0]
        self.lml = (-0.5 * (Ytr * self.alpha).sum() - Ytr.shape[1] * np.log(np.diag(L)).sum())

    def _k(self, A, B):
        A = A.astype(np.float32); B = B.astype(np.float32)  # float32: the kernel is the GP's main cost
        d2 = np.clip((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0, None)
        s, l, w = self.ls
        K = (1 - w) * np.exp(d2 * np.float32(-0.5 / l ** 2))
        if w > 0:
            K += w * np.exp(d2 * np.float32(-0.5 / s ** 2))
        return (self.sf2 * K).astype(np.float64)

    def predict(self, Xte):
        Ks = self._k(Xte, self.Xtr)
        mu = Ks @ self.alpha + np.c_[np.ones(len(Xte)), Xte - self.c0] @ self.beta
        v = solve_triangular(self.cf[0], Ks.T, lower=True)
        var = np.clip(self.sf2 - (v ** 2).sum(0), 1e-12, None)
        return mu, np.sqrt(var)


def fit_gp(X, Y, cfg: AdaptiveConfig, ls=None):
    if ls is not None:
        return GP(X, Y, ls, cfg.noise)
    best = None
    for ls in cfg.lengthscales:
        g = GP(X, Y, ls, cfg.noise)
        if best is None or g.lml > best.lml:
            best = g
    return best


class AdaptiveGPDIC:
    def __init__(self, ref, grid: Grid, cfg: AdaptiveConfig | None = None, roi=None, prior_model=None):
        """roi: optional boolean node mask (grid shape); nodes outside are never correlated and return NaN."""
        self.ref = ref
        self.roi = np.ones(grid.shape, bool) if roi is None else roi.astype(bool)
        # optional learned prior (dic.learn.AIDIC): replaces the DIS flow in cfg.flow modes; its calibrated
        # per-node sigma replaces the flow roughness as the "unsure here" signal
        self.prior_model = prior_model
        self.R = Reference(ref)
        self.grid, self.cfg = grid, cfg or AdaptiveConfig()
        for M in {self.cfg.M, self.cfg.M_small}:  # reference-only precomputation (once per test, not timed per frame)
            self.R.precompute(grid.centres, M)
        self.hist = []          # previous reconstructions (U, V)
        self.prev_img = ref
        self.prev_params = None  # (n, 6) IC-GN params of last frame (for warm-starting gradients)
        self.critical = np.zeros(grid.shape, bool)
        self.watch = np.zeros(grid.shape, bool)  # nodes the early warning asks to measure (set by dic.api.LiveDIC)
        self.ls = None
        self.lattice = np.zeros(grid.shape, bool)
        c = self.cfg.coarse
        self.lattice[::c, ::c] = True
        self.lattice[-1, ::c] = True; self.lattice[::c, -1] = True; self.lattice[-1, -1] = True
        self.lattice &= self.roi

    # ---- helpers -------------------------------------------------------------------------------------
    def _noise_terms(self):
        """Per node, from the reference image only: subset grey-level variance s2 and gradient energies
        sum(gx^2), sum(gy^2) over the (2M+1)^2 subset. Cached."""
        if getattr(self, "_nt", None) is None:
            import cv2
            f = self.ref.astype(np.float64)
            k = 2 * self.cfg.M + 1
            gy, gx = np.gradient(f)
            box = lambda a: cv2.boxFilter(a, -1, (k, k), normalize=False, borderType=cv2.BORDER_REFLECT)  # noqa: E731
            n = k * k
            mean = box(f) / n
            s2 = np.maximum(box(f * f) / n - mean ** 2, 1e-6)
            xs, ys = self.grid.centres[:, 0], self.grid.centres[:, 1]
            sh = self.grid.shape
            self._nt = (s2[ys, xs].reshape(sh), box(gx * gx)[ys, xs].reshape(sh) + 1e-6,
                        box(gy * gy)[ys, xs].reshape(sh) + 1e-6)
        return self._nt

    def _meas_sigma(self, zncc):
        """Per-node sigma of a correlated node.
        "noise" model: with independent noise sigma_n in both images and subset contrast s, ZNCC ~ s^2 / (s^2 +
        sigma_n^2), so sigma_n^2 = s^2 (1 - Z) / Z; the subset-DIC displacement error is then ~ sigma_n *
        sqrt(1 / sum(gx^2) + 1 / sum(gy^2)) (Pan et al. 2010, SSSIG). One factor kappa is calibrated on the
        calibration sequence. Low ZNCC from image noise (real SEM) then gives a moderate sigma, not 0.5 px.
        "table": calibrated (zncc_lo, sigma) bins."""
        if self.cfg.meas_model == "noise":
            s2, gxx, gyy = self._noise_terms()
            z = np.clip(zncc, 0.05, 0.99999)
            sn = np.sqrt(s2 * (1 - z) / z)
            return np.maximum(self.cfg.meas_kappa * sn * np.sqrt(1 / gxx + 1 / gyy), 1e-3)
        s = np.full(zncc.shape, 0.01)
        for lo, sig in sorted(self.cfg.meas_sigma):  # ascending: higher ZNCC bins overwrite
            s[zncc >= lo] = sig
        return s

    def _correlate(self, gc, cur, idx, Pu, Pv, grads, M_map, cold=False):
        """IC-GN on flat node indices idx, starting from the prior. Returns u, v, zncc, iterations."""
        g = self.grid
        cfg = self.cfg
        u = np.zeros(len(idx)); v = np.zeros(len(idx)); z = np.zeros(len(idx)); its = 0
        for M in np.unique(M_map[idx]):
            sel = np.where(M_map[idx] == M)[0]
            ii = idx[sel]
            p0 = np.zeros((len(ii), 6))
            p0[:, 0] = Pu.ravel()[ii]; p0[:, 3] = Pv.ravel()[ii]
            ux, uy, vx, vy = grads
            p0[:, 1] = ux.ravel()[ii]; p0[:, 2] = uy.ravel()[ii]; p0[:, 4] = vx.ravel()[ii]; p0[:, 5] = vy.ravel()[ii]
            if cold:
                d, _ = integer_search(self.ref, cur, g.centres[ii], int(M), p0[:, [0, 3]], cfg.radius)
                p0[:, 0], p0[:, 3] = d[:, 0], d[:, 1]
                p0[:, [1, 2, 4, 5]] = 0
            p, zz, it, _ = icgn(self.R, gc, g.centres[ii], p0, int(M), ids=ii)
            u[sel], v[sel], z[sel] = p[:, 0], p[:, 3], zz
            its += int(it.sum())
        return u, v, z, its

    # ---- main ----------------------------------------------------------------------------------------
    def __call__(self, cur, _flow_prior=None, _t0=None):
        cfg, g = self.cfg, self.grid
        t0 = _t0 if _t0 is not None else time.perf_counter()
        gc = prepare_current(cur)
        n_nodes = g.n
        measured = np.zeros(g.shape, bool)
        mu = np.zeros(g.shape); mv = np.zeros(g.shape); mz = np.full(g.shape, np.nan)
        iters = 0
        stages = np.zeros(g.shape, int)  # stage in which a node was measured (1..), 0 = not measured

        flow = None
        if _flow_prior is not None:
            flow = _flow_prior
        elif cfg.flow == "always" or (cfg.flow == "first" and not self.hist):
            flow = self._flow(cur)
        if not self.hist and flow is not None:
            return self._from_flow(cur, gc, flow, t0)
        if not self.hist:  # first frame: full DIC (cold)
            idx = np.where(self.roi.ravel())[0]
            s = global_shift(self.ref, cur)
            Pu = np.full(g.shape, s[0]); Pv = np.full(g.shape, s[1])
            zero = (np.zeros(g.shape),) * 4
            M_map = np.full(g.shape, cfg.M).ravel()
            u, v, z, iters = self._correlate(gc, cur, idx, Pu, Pv, zero, M_map, cold=True)
            self._set_thresholds(z)
            mu.flat[idx], mv.flat[idx], mz.flat[idx] = u, v, z
            measured[:] = self.roi; stages[self.roi] = 1
            U, V = mu.copy(), mv.copy()
            sd = np.zeros(g.shape)
            return self._finish(cur, U, V, sd, measured, mz, stages, iters, t0, n_fallback=0,
                                prior=(Pu, Pv), ls=np.nan)

        # 1. prior
        U1, V1 = self.hist[-1]
        if len(self.hist) >= 2 and cfg.velocity:
            U2, V2 = self.hist[-2]
            dU, dV = U1 - U2, V1 - V2
        else:
            dU, dV = np.zeros(g.shape), np.zeros(g.shape)
        drift = np.zeros(2) if _flow_prior is not None else global_shift(self.prev_img, cur)
        dU0, dV0 = dU - dU.mean(), dV - dV.mean()
        Pu = U1 + dU0 + drift[0]; Pv = V1 + dV0 + drift[1]
        if flow is not None and cfg.flow_prior and _flow_prior is None:
            Pu, Pv = flow[0].copy(), flow[1].copy()
        if cfg.raw_start and flow is not None and getattr(self, "_flow_raw", None) is not None \
                and (cfg.flow_prior or _flow_prior is not None):
            rough_m = flow[2] > cfg.rough_thr
            Pu, Pv = Pu.copy(), Pv.copy()
            Pu[rough_m] = self._flow_raw[0][rough_m]; Pv[rough_m] = self._flow_raw[1][rough_m]
        exx, eyy, exy, eeq = strain_from_grid(Pu, Pv, g.step)
        gy, gx = np.gradient(eeq, g.step)
        grad = np.hypot(gx, gy)
        grads = tuple(np.gradient(F, g.step)[k] for F in (Pu, Pv) for k in (1, 0))  # ux, uy, vx, vy
        M_map = np.full(g.shape, cfg.M)
        crit_zone = ndimage.binary_dilation(self.critical, iterations=1)
        if cfg.adapt_subset:
            M_map[(grad > cfg.grad_small) | crit_zone] = cfg.M_small
        M_map = M_map.ravel()

        if flow is not None:  # change gating by optical flow: re-measure where flow and prior disagree
            Fu, Fv, rough = flow
            d = np.hypot(Fu - Pu - np.median(Fu - Pu), Fv - Pv - np.median(Fv - Pv))
            crit_zone = crit_zone | (d > cfg.flow_thr) | (rough > cfg.rough_thr)

        # 2. stage 1: coarse lattice + critical zone + "where it moves": nodes whose last increment departs
        # from an affine (uniform-strain) increment locally by more than act_thr px (see _nonaffine)
        first = self.lattice | crit_zone | self.watch
        if len(self.hist) >= 2:
            inc = np.hypot(*self._nonaffine(U1 - self.hist[-2][0], V1 - self.hist[-2][1]))
            # noise-adaptive: in a noisy image every increment departs from affine by the measurement noise, so the
            # threshold is raised to act_k sigma of the increments (median of a 2-D magnitude = 1.177 sigma) when above act_thr
            thr_act = max(cfg.act_thr, cfg.act_k * float(np.median(inc[self.roi])) / 1.177) if cfg.act_k else cfg.act_thr
            self.last_act_thr = thr_act
            act = ndimage.binary_dilation(inc > thr_act, iterations=1) & ~first
            cap = int(cfg.act_cap * g.n)
            if act.sum() > cap:
                thr = np.sort(ndimage.maximum_filter(inc, 3)[act])[::-1][cap - 1]
                act &= ndimage.maximum_filter(inc, 3) >= thr
            first |= act
        first = (first & self.roi).ravel()
        idx = np.where(first)[0]
        u, v, z, it = self._correlate(gc, cur, idx, Pu, Pv, grads, M_map)
        iters += it
        self._set_thresholds(z[self.lattice.ravel()[idx]])
        mu.flat[idx], mv.flat[idx], mz.flat[idx] = u, v, z
        measured.flat[idx] = True; stages.flat[idx] = 1

        # Kalman-style update of the prior: measured - U1 = a * increment + c (per component)
        good = measured & ~crit_zone & (mz >= self._zc)
        if len(self.hist) >= 2 and good.sum() > 10:
            for (P, M_, Uprev, d0, k) in ((Pu, mu, U1, dU0, 0), (Pv, mv, V1, dV0, 1)):
                A = np.stack([d0[good], np.ones(good.sum())], 1)
                (a, c), *_ = np.linalg.lstsq(A, M_[good] - Uprev[good], rcond=None)
                P[:] = Uprev + a * d0 + c

        budget = int(cfg.budget * n_nodes) + int(measured.sum())
        Xall = g.centres.astype(float)
        stage = 1
        gp = None
        for frac in cfg.stage_fracs:
            good = measured & ~crit_zone & (mz >= self._zc)
            gi = self._gp_nodes(good, measured)
            res = np.stack([mu.ravel()[gi] - Pu.ravel()[gi], mv.ravel()[gi] - Pv.ravel()[gi]], 1)
            ls = gp.ls if gp is not None else (None if len(self.hist) % cfg.ls_every == 1 or self.ls is None else self.ls)
            gp = fit_gp(Xall[gi], res, cfg, ls=ls)
            self.ls = gp.ls
            um = np.where((~measured & self.roi).ravel())[0]
            _, sd_u = gp.predict(Xall[um])
            sd = np.zeros(n_nodes); sd[um] = sd_u * cfg.sigma_scale
            if sd.max(initial=0) < cfg.tol or measured.sum() >= budget:
                break
            stage += 1
            k = min(int(frac * budget), budget - int(measured.sum()))
            if k <= 0:
                break
            if cfg.adaptive_placement:
                score = sd.reshape(g.shape) * (1 + cfg.beta * grad / (np.quantile(grad, 0.99) + 1e-12))
            else:
                score = np.random.default_rng(len(self.hist) * 10 + stage).random(g.shape)
            score[measured | ~self.roi] = -np.inf
            new = self._pick(score, k)
            idx = np.where(new.ravel())[0]
            u, v, z, it = self._correlate(gc, cur, idx, Pu, Pv, grads, M_map)
            iters += it
            mu.flat[idx], mv.flat[idx], mz.flat[idx] = u, v, z
            measured.flat[idx] = True; stages.flat[idx] = stage

        # 5. fallback around critical nodes
        crit = measured & (mz < self._zc)
        zone = ndimage.binary_dilation(crit, iterations=cfg.fallback_r) if crit.any() else crit
        zone &= self.roi
        todo = zone & ~(measured & (M_map.reshape(g.shape) == cfg.M_small))
        n_fallback = 0
        if todo.any():
            M_fb = M_map.copy(); M_fb[zone.ravel()] = cfg.M_small
            idx = np.where(todo.ravel())[0]
            # warm start from the prior with small subsets first; a cold integer search with normal-size
            # subsets only where that still fails, keeping the higher ZNCC (a cold search with small subsets
            # produced wild outliers on the test set: pattern loss, clipping, coarse speckle)
            u, v, z, it = self._correlate(gc, cur, idx, Pu, Pv, grads, M_fb)
            iters += it
            bad = z < self._zk
            if bad.any():
                M_n = np.full_like(M_fb, cfg.M)
                u2, v2, z2, it2 = self._correlate(gc, cur, idx[bad], Pu, Pv, grads, M_n, cold=True)
                iters += it2
                better = z2 > z[bad]
                bi = np.where(bad)[0][better]
                u[bi], v[bi], z[bi] = u2[better], v2[better], z2[better]
            mu.flat[idx], mv.flat[idx], mz.flat[idx] = u, v, z
            n_fallback = int(len(idx) - (measured.ravel()[idx]).sum())
            measured.flat[idx] = True; stages.flat[idx] = 9
        self.critical = measured & (mz < self._zc)

        # final GP (with everything that is reliable) and reconstruction
        good = measured & ~zone & (mz >= self._zc)
        gi = self._gp_nodes(good, measured)
        res = np.stack([mu.ravel()[gi] - Pu.ravel()[gi], mv.ravel()[gi] - Pv.ravel()[gi]], 1)
        gp = fit_gp(Xall[gi], res, cfg, ls=gp.ls if gp is not None else None)
        um = np.where((~measured & self.roi).ravel())[0]
        m = np.zeros((n_nodes, 2)); sd = np.zeros(n_nodes)
        if len(um):
            m[um], s_u = gp.predict(Xall[um]); sd[um] = s_u * cfg.sigma_scale
        sd = sd.reshape(g.shape)
        U = Pu + m[:, 0].reshape(g.shape); V = Pv + m[:, 1].reshape(g.shape)
        # trust a correlated value only if its ZNCC is above the crack threshold; otherwise keep the
        # prediction (the node is flagged and gets confidence 0 in _finish)
        keep = measured & (np.nan_to_num(mz, nan=1.0) >= self._zk)
        U[keep] = mu[keep]; V[keep] = mv[keep]
        return self._finish(cur, U, V, sd, measured, mz, stages, iters, t0, n_fallback, prior=(Pu, Pv),
                            ls=gp.ls)

    def _set_thresholds(self, z):
        """Critical / crack ZNCC thresholds: the configured values, lowered for images whose typical ZNCC is
        lower (real SEM pairs): median - 6 / 15 robust sigmas of this frame's stage-1 ZNCC."""
        z = z[np.isfinite(z)]
        if len(z) < 20:
            self._zc, self._zk = self.cfg.z_crit, self.cfg.z_crack
            return
        med = float(np.median(z)); mad = 1.4826 * float(np.median(np.abs(z - med)))
        self._zc = min(self.cfg.z_crit, med - 6 * mad)
        self._zk = min(self.cfg.z_crack, med - 15 * mad)

    def _flow(self, cur):
        """DIS flow reference -> current (warm-started), box-smoothed over a subset window and sampled at the
        nodes, plus the local std of the raw flow (high at discontinuities and where the flow is unreliable)."""
        import cv2
        g, M = self.grid, self.cfg.M
        if self.prior_model is not None:
            r = self.prior_model(cur)
            # sigma scaled so that cfg.rough_thr (0.15 for flow roughness) maps to ai_sigma_thr
            return r["U"], r["V"], r["sigma"] * (self.cfg.rough_thr / self.cfg.ai_sigma_thr)
        if not hasattr(self, "_dis"):
            self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            self._flowprev = None
        u8 = lambda a: a if a.dtype == np.uint8 else np.clip(np.round(a), 0, 255).astype(np.uint8)  # noqa: E731
        f = self._dis.calc(u8(self.ref), u8(cur), None if self._flowprev is None else self._flowprev.copy())
        self._flowprev = f
        self._flow_raw = (f[g.Y, g.X, 0].astype(float), f[g.Y, g.X, 1].astype(float))
        k = (2 * M + 1, 2 * M + 1)
        m = cv2.blur(f, k)
        var = np.clip(cv2.blur(f * f, k) - m * m, 0, None).sum(-1)
        return (m[g.Y, g.X, 0].astype(float), m[g.Y, g.X, 1].astype(float), np.sqrt(var[g.Y, g.X]))

    def _from_flow(self, cur, gc, flow, t0):
        """No history (first frame or a single image pair): the smoothed flow is the prior, then the normal
        stages run (lattice + rough-flow nodes, GP stages, fallback)."""
        Fu, Fv, rough = flow
        self.hist = [(Fu, Fv)]
        self.prev_img = self.ref
        self._flow_first = rough > self.cfg.rough_thr
        out = self.__call__(cur, _flow_prior=(Fu, Fv, rough), _t0=t0)
        self.hist = self.hist[-1:]
        return out

    def _gp_nodes(self, good, measured):
        """Training nodes for the GP: reliable measured nodes near unmeasured ones (only those inform the
        prediction), randomly thinned to gp_max to bound the O(n^3) cost."""
        near = ndimage.binary_dilation(~measured, iterations=3)
        gi = np.where((good & near).ravel())[0]
        if len(gi) < 20:
            gi = np.where(good.ravel())[0]
        if len(gi) > self.cfg.gp_max:
            gi = np.sort(np.random.default_rng(len(gi)).choice(gi, self.cfg.gp_max, replace=False))
        return gi

    def _nonaffine(self, dU, dV, w=5):
        """Part of an increment field that a local affine field cannot explain: increment minus its w x w
        node mean (the mean of a linear field is its centre value, so uniform strain and rigid motion give 0;
        a band or crack whose rate changes over a few nodes does not)."""
        return [F - ndimage.uniform_filter(F, w, mode="reflect") for F in (dU, dV)]

    def _pick(self, score, k):
        """Greedy top-k with a one-node exclusion radius."""
        order = np.argsort(score, axis=None)[::-1]
        taken = np.zeros(score.shape, bool); block = np.zeros(score.shape, bool)
        H, W = score.shape
        cnt = 0
        for o in order:
            if cnt >= k or not np.isfinite(score.flat[o]):
                break
            r, c = divmod(int(o), W)
            if block[r, c]:
                continue
            taken[r, c] = True; cnt += 1
            block[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = True
        if cnt < k:  # fill remaining without exclusion
            rest = [o for o in order if np.isfinite(score.flat[o]) and not taken.flat[o]][:k - cnt]
            taken.flat[rest] = True
        return taken

    def _finish(self, cur, U, V, sd, measured, mz, stages, iters, t0, n_fallback, prior, ls):
        cfg = self.cfg
        exx, eyy, exy, eeq = strain_from_grid(U, V, self.grid.step)
        sig = np.where(measured, self._meas_sigma(np.nan_to_num(mz, nan=1.0)), np.hypot(sd, cfg.noise))
        tau = 0.05
        conf = 1 - np.exp(-tau ** 2 / (2 * sig ** 2))  # P(|error| < tau) for an isotropic 2-D Gaussian
        crack = measured & (np.nan_to_num(mz, nan=1.0) < self._zk)
        conf[crack] = 0.0
        ms = (time.perf_counter() - t0) * 1e3
        self.hist.append((U.copy(), V.copy()))
        self.hist = self.hist[-2:]
        self.prev_img = cur
        return dict(U=U, V=V, exx=exx, eyy=eyy, exy=exy, eeq=eeq, sd=sd, sigma=sig, conf=conf, crack=crack,
                    measured=measured, stages=stages, zncc=mz, ms=ms, n_subsets=int(measured.sum()),
                    n_fallback=n_fallback, iters=iters, prior=prior, ls=ls)
