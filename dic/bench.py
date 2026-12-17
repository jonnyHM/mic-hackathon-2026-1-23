"""Shared benchmark code: method registry, region masks and per-frame metrics against ground truth."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .adaptive import AdaptiveConfig, AdaptiveGPDIC
from .features import DotTracker
from .fields import FullDIC, Grid, OpenPIV, OpticalFlow, equivalent_strain, strain_from_grid
from .synth import displacement, gt_strain, load_of, near_crack

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def regions(g: Grid, n, p, M=15):
    """Boolean node masks: crack zone (subset touches the open crack, +1 node), band (|normal distance|
    < 2 band widths + subset half-width, once the band exists) and smooth (the rest)."""
    X, Y = g.X.astype(float), g.Y.astype(float)
    crack = near_crack(X, Y, n, p, M + g.step)
    t = load_of(n, p)
    band = np.zeros(g.shape, bool)
    if t > 0.3:
        th = np.deg2rad(p.BAND_ANGLE)
        nrm = np.cos(th) * (X - p.BAND_X * p.W) + np.sin(th) * (Y - p.H / 2)
        band = np.abs(nrm) < 2 * p.BAND_W + M
    band &= ~crack
    smooth = ~crack & ~band
    return dict(smooth=smooth, band=band, crack=crack)


def load_cfg(**over):
    cfg = AdaptiveConfig(**over)
    f = RES / "calibration.json"
    if not f.exists():  # installed package: calibration shipped with the code
        f = Path(__file__).resolve().parent / "resources" / "calibration.json"
    if f.exists():
        c = json.loads(f.read_text())
        cfg.sigma_scale = c["sigma_scale"]
        cfg.meas_sigma = tuple(tuple(x) for x in c["meas_sigma"])
        if "meas_kappa" in c and "meas_kappa" not in over:
            cfg.meas_kappa = c["meas_kappa"]
            if "meas_model" not in over:  # noise-propagation sigma: calibrated on real 2500x pair cover90 0.87 vs
                cfg.meas_model = "noise"  # 0.21 for the ZNCC table (results/real_confidence.json)
    return cfg


METHODS = {
    "full_dic_cold": lambda ref, g: FullDIC(ref, g, warm=False),
    "full_dic_warm": lambda ref, g: FullDIC(ref, g, warm=True),
    "full_dic_warm_M8": lambda ref, g: FullDIC(ref, g, M=8, warm=True),
    "dis_flow": lambda ref, g: OpticalFlow(ref, g, "dis"),
    "openpiv": lambda ref, g: OpenPIV(ref, g),
    "farneback_flow": lambda ref, g: OpticalFlow(ref, g, "farneback"),
    "gp_dic": lambda ref, g: AdaptiveGPDIC(ref, g, load_cfg()),
    "gp_dic_uniform": lambda ref, g: AdaptiveGPDIC(ref, g, load_cfg(adaptive_placement=False, act_thr=1e9,
                                                                   adapt_subset=False)),
    "gp_dic_fixedsubset": lambda ref, g: AdaptiveGPDIC(ref, g, load_cfg(adapt_subset=False)),
    "gp_dic_flow": lambda ref, g: AdaptiveGPDIC(ref, g, load_cfg(flow="always")),
    "gp_dic_flowfirst": lambda ref, g: AdaptiveGPDIC(ref, g, load_cfg(flow="first")),
    "dot_tracking": lambda ref, g: DotTracker(ref, g, Mf=7, mls_sigma=8.0),
}


def aidic(ref, g, refine=0.0, tag=""):
    """The trained AI path (dic.learn.AIDIC) with the conformal sigma scale from training."""
    import torch
    from .learn import AIDIC, build_model
    m = build_model()
    m.load_state_dict(torch.load(ROOT / "models" / f"aidic{tag}.pt", map_location="cpu"))
    info = json.loads((ROOT / "results" / f"aidic_train{tag}.json").read_text())
    return AIDIC(ref, g, m, sigma_scale=info["sigma_scale"], refine=refine)


def ai_gp(ref, g, flow="always", tag=""):
    """Network prior (Figure 1 AI path) + adaptive GP-DIC refinement where the network is unsure."""
    return AdaptiveGPDIC(ref, g, load_cfg(flow=flow), prior_model=aidic(ref, g, tag=tag))


METHODS.update({
    "ai_gp_dic": lambda ref, g: ai_gp(ref, g, "always"),
    "ai_gp_dic_first": lambda ref, g: ai_gp(ref, g, "first"),
    "ai_dic": lambda ref, g: aidic(ref, g),
    "ai_dic_refine10": lambda ref, g: aidic(ref, g, 0.10),
    "ai_dic_refine25": lambda ref, g: aidic(ref, g, 0.25),
    "ai_gp_dic_gpu": lambda ref, g: ai_gp(ref, g, "always", tag="_gpu"),
    "ai_dic_gpu": lambda ref, g: aidic(ref, g, tag="_gpu"),
    "ai_dic_gpu_ls": lambda ref, g: aidic(ref, g, tag="_gpu_ls"),
})


def rms(a):
    return float(np.sqrt(np.mean(a ** 2))) if a.size else np.nan


def run(method, frames, p, g, z_crack=0.95, keep=False, tag=""):
    algo = METHODS[method](frames[0], g)
    rows, store = [], {k: [] for k in ("U", "V", "eeq", "conf", "measured", "crack", "sigma", "zncc", "stages")}
    for n in range(1, len(frames)):
        r = algo(frames[n])
        u, v = displacement(g.X.astype(float), g.Y.astype(float), n, p)
        exx_t, eyy_t, exy_t = gt_strain(g.X.astype(float), g.Y.astype(float), n, p)
        exx, eyy, exy, eeq = strain_from_grid(r["U"], r["V"], g.step)
        eeq_t = equivalent_strain(exx_t, eyy_t, exy_t)
        e = np.hypot(r["U"] - u, r["V"] - v)
        reg = regions(g, n, p)
        crack_pred = r.get("crack")
        if crack_pred is None:
            z = r["zncc"]
            crack_pred = np.nan_to_num(z, nan=1.0) < z_crack
        truth = near_crack(g.X.astype(float), g.Y.astype(float), n, p, 15)
        row = dict(method=method, frame=n, load=load_of(n, p), ms=r["ms"], n_subsets=r["n_subsets"],
                   frac_subsets=r["n_subsets"] / g.n, iters=r["iters"], n_fallback=r.get("n_fallback", 0),
                   crack_tp=int((crack_pred & truth).sum()), crack_fp=int((crack_pred & ~truth).sum()),
                   crack_fn=int((~crack_pred & truth).sum()))
        for name, m in reg.items():
            row[f"disp_rmse_{name}"] = rms(e[m])
            row[f"exx_rmse_{name}"] = rms((exx - exx_t)[m])
            row[f"eeq_rmse_{name}"] = rms((eeq - eeq_t)[m])
        valid = ~reg["crack"]
        row["disp_rmse_all"] = rms(e[valid])
        row["disp_max_all"] = float(e[valid].max())
        row["eeq_rmse_all"] = rms((eeq - eeq_t)[valid])
        if "sigma" in r:
            sig = r["sigma"][valid]
            row["cover90"] = float(np.mean(e[valid] <= sig * np.sqrt(2 * np.log(10))))
            conf = r["conf"][valid]
            row["conf_mean"] = float(conf.mean())
            row["frac_err_lt_tau"] = float(np.mean(e[valid] < 0.05))
        rows.append(row)
        if keep:
            store["U"].append(r["U"]); store["V"].append(r["V"]); store["eeq"].append(eeq)
            store["conf"].append(r.get("conf", np.ones(g.shape)))
            store["measured"].append(r["measured"]); store["crack"].append(crack_pred)
            store["sigma"].append(r.get("sigma", np.zeros(g.shape)))
            store["zncc"].append(np.nan_to_num(r["zncc"], nan=1.0))
            store["stages"].append(r.get("stages", np.zeros(g.shape, int)))
        print(f"{method:24s} frame {n:2d}  {r['ms']:7.0f} ms  subsets {r['n_subsets']:5d}  "
              f"rmse {row['disp_rmse_all']:.4f}  smooth {row['disp_rmse_smooth']:.4f}  band {row['disp_rmse_band']:.4f}",
              end="\r")
    print()
    if keep:
        np.savez_compressed(RES / f"fields_{tag}{method}.npz", **{k: np.array(v) for k, v in store.items()})
    return rows




class _LiveWrap:
    """LiveDIC (task API) as a benchmark method; incremental mode re-references every `rereference` frames."""

    def __init__(self, ref, g, mode="incremental", rereference=5, cfg=None):
        from .api import LiveDIC
        self.live = LiveDIC(ref, pixel_size_um=1.0, mode=mode, step=g.step, margin=g.margin,
                            cfg=cfg or load_cfg(), rereference=rereference)

    def __call__(self, cur):
        o = self.live(cur)
        return dict(U=o["u_px"], V=o["v_px"], zncc=np.ones_like(o["u_px"]), ms=o["runtime_ms"],
                    n_subsets=o["n_subsets"], iters=0, measured=o["measured"], crack=o["crack"],
                    conf=o["confidence"])


METHODS.update({
    "live_incremental": lambda ref, g: _LiveWrap(ref, g, "incremental", 5),
    "live_reference": lambda ref, g: _LiveWrap(ref, g, "reference"),
    # current method (flow prior + raw start) through the task API, reference vs automatic incremental switch
    "live_ref_raw": lambda ref, g: _LiveWrap(ref, g, "reference",
                                            cfg=load_cfg(flow="always", flow_prior=True, raw_start=True)),
    "live_auto_raw": lambda ref, g: _LiveWrap(ref, g, "auto",
                                             cfg=load_cfg(flow="always", flow_prior=True, raw_start=True)),
})

from .fields import ScanCorrected  # noqa: E402

for _m in ["gp_dic", "gp_dic_flow", "ai_dic", "dis_flow", "full_dic_warm"]:
    METHODS[_m + "_scan"] = (lambda m: lambda ref, g: ScanCorrected(METHODS[m](ref, g)))(_m)

from .fields import MixedResDIC  # noqa: E402
METHODS["mixed_res_dic"] = lambda ref, g: MixedResDIC(ref, g)
METHODS["mixed_res_dic_small"] = lambda ref, g: MixedResDIC(ref, g, M_grad=8)
METHODS["mixed_res_dic_small_scan"] = lambda ref, g: ScanCorrected(MixedResDIC(ref, g, M_grad=8))
METHODS["mixed_flow_scan"] = lambda ref, g: ScanCorrected(MixedResDIC(ref, g, M_grad=8, flow_init=True))
METHODS["ai_dic_semlike_scan"] = lambda ref, g: ScanCorrected(aidic(ref, g, tag="_semlike"))
METHODS["ai_dic_semlike_long_scan"] = lambda ref, g: ScanCorrected(aidic(ref, g, tag="_semlike_long"))
METHODS["ai_dic_gpu_scan"] = lambda ref, g: ScanCorrected(aidic(ref, g, tag="_gpu"))
METHODS["ai_dic_gpu_ls_scan"] = lambda ref, g: ScanCorrected(aidic(ref, g, tag="_gpu_ls"))
METHODS["gp_dic_flowprior_scan"] = lambda ref, g: ScanCorrected(AdaptiveGPDIC(ref, g, load_cfg(flow="always", flow_prior=True)))
METHODS["gp_dic_flowprior_raw_scan"] = lambda ref, g: ScanCorrected(AdaptiveGPDIC(ref, g, load_cfg(flow="always", flow_prior=True,
                                                                                               raw_start=True)))
