"""Per-step error export for the 'diagnosis' video (synthetic test cases only, exact ground truth).

python scripts/export_diagnosis.py OUT_DIR CASE [CASE ...]   e.g. T04_combined T08_sem_drift_scan

Steps of our method (dic.adaptive.AdaptiveGPDIC with flow="always", flow_prior=True, as gp_dic_flowprior_scan):
  flow   : DIS optical flow on the whole image (dic.fields.OpticalFlow "dis"), sampled at the nodes.
  prior  : the prior the GP-DIC starts from (smoothed DIS flow, output key "prior").
  final  : GP mean + IC-GN subsets where the GP variance is high, the motion changed or ZNCC dropped, plus full
           DIC fallback on crack/pattern-loss nodes (AdaptiveGPDIC.__call__, stages 1..9).
  scan   : final after the SEM row-offset correction (dic.fields.scan_row_offsets / ScanCorrected).
  strain : exx from the scan-corrected field (dic.fields.strain_from_grid) vs the analytic exx.
Baseline: classical full DIC, warm-started, same scan correction (full_dic_warm_scan).
Writes OUT_DIR/<case>/frame_NN.npz, OUT_DIR/steps_<case>.csv, OUT_DIR/classical_<case>.csv.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dic.adaptive import AdaptiveGPDIC  # noqa: E402
from dic.bench import load_cfg, regions  # noqa: E402
from dic.fields import FullDIC, Grid, OpticalFlow, scan_row_offsets, strain_from_grid  # noqa: E402
from dic.synth import displacement, gt_strain  # noqa: E402
from score_testset import load_case  # noqa: E402


def rms(a):
    return float(np.sqrt(np.mean(a ** 2))) if a.size else np.nan


def corr(U, V):
    return U - scan_row_offsets(U)[:, None], V - scan_row_offsets(V)[:, None]


def errs(U, V, u, v, reg):
    e = np.hypot(U - u, V - v)
    return {f"rmse_{k}_px": rms(e[m]) for k, m in reg.items()}


def main():
    out = Path(sys.argv[1]); cases = sys.argv[2:]
    g = Grid()
    for case in cases:
        frames, p = load_case(ROOT / "data" / "testset", case)
        (out / case).mkdir(parents=True, exist_ok=True)
        ours = AdaptiveGPDIC(frames[0], g, load_cfg(flow="always", flow_prior=True))
        flow = OpticalFlow(frames[0], g, "dis")
        full = FullDIC(frames[0], g, warm=True)
        rows, base = [], []
        for n in range(1, len(frames)):
            X, Y = g.X.astype(float), g.Y.astype(float)
            u, v = displacement(X, Y, n, p)
            exx_t = gt_strain(X, Y, n, p)[0]
            reg = regions(g, n, p)
            t0 = time.perf_counter(); F = flow(frames[n]); t_flow = (time.perf_counter() - t0) * 1e3
            r = ours(frames[n])
            Pu, Pv = r["prior"]
            t0 = time.perf_counter(); SU, SV = corr(r["U"], r["V"]); t_scan = (time.perf_counter() - t0) * 1e3
            exx = strain_from_grid(SU, SV, g.step)[0]
            steps = [("flow", F["U"], F["V"], t_flow), ("prior", Pu, Pv, np.nan),
                     ("final", r["U"], r["V"], r["ms"]), ("scan", SU, SV, t_scan)]
            for name, U, V, ms in steps:
                rows.append(dict(case=case, frame=n, step=name, ms=round(ms, 2), **errs(U, V, u, v, reg)))
            rows.append(dict(case=case, frame=n, step="strain", ms=np.nan,
                             **{f"rmse_{k}_px": np.nan for k in reg},
                             **{f"exx_rmse_{k}_pct": rms((exx - exx_t)[m]) * 100 for k, m in reg.items()}))
            B = full(frames[n]); BU, BV = corr(B["U"], B["V"])
            bexx = strain_from_grid(BU, BV, g.step)[0]
            base.append(dict(case=case, frame=n, step="classical_full_dic", ms=round(B["ms"], 2),
                             **errs(BU, BV, u, v, reg),
                             **{f"exx_rmse_{k}_pct": rms((bexx - exx_t)[m]) * 100 for k, m in reg.items()}))
            np.savez_compressed(out / case / f"frame_{n:02d}.npz", ref=frames[0], cur=frames[n],
                                grid_x=g.xs, grid_y=g.ys, u_true=u, v_true=v, exx_true=exx_t,
                                u_flow=F["U"], v_flow=F["V"], u_prior=Pu, v_prior=Pv,
                                u_final=r["U"], v_final=r["V"], u_scan=SU, v_scan=SV, exx_final=exx,
                                u_classical=BU, v_classical=BV, exx_classical=bexx,
                                icgn_measured=r["measured"], stage=r["stages"], conf=r["conf"],
                                sigma=r["sigma"], zncc=np.nan_to_num(r["zncc"], nan=1.0), crack_flag=r["crack"],
                                region_smooth=reg["smooth"], region_band=reg["band"], region_crack=reg["crack"])
            print(case, n, {k: round(v, 4) for k, v in rows[-2].items() if k.startswith("rmse")}, flush=True)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        for name, data in ((f"steps_{case}.csv", rows), (f"classical_{case}.csv", base)):
            with open(out / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, list(dict.fromkeys(k for r in data for k in r)))
                w.writeheader(); w.writerows(data)


if __name__ == "__main__":
    main()
