"""Our method vs classical DIC on three external datasets (images private / third-party, never
committed; prepare them as 8-bit npz files first: pairs with ref, cur[, roi]; a sequence with frames[, roi]).

python scripts/run_newdata.py DIR   -> results/newdata.csv, results/newdata_sequence.csv

- crack  : Ncorr compact-tension sample (optical, 0.5x as in Ncorr's loadfile.m, ROI given).
- pillar : Cr2AlC micropillar before/after compression, SEM (Puerstl et al., Cambridge, doi 10.17863/CAM.58215,
           CC BY 4.0), 0.5x.
- hole   : Ncorr sample12, open-hole CFRP plate, 12 images (optical, ROI given).
No ground truth exists. Reference = classical IC-GN on every node started from the DIS flow (what a seeded DIC
such as Ncorr does). Also reported: classical DIC started from a global shift + integer search (cold), DIS flow
alone, and our GP-DIC (single pair: flow prior; sequence: flow prior every image).
Agreement = RMS difference to the reference on ROI nodes whose reference ZNCC is in the top 90 %.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.adaptive import AdaptiveGPDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.fields import FullDIC, Grid, OpticalFlow, strain_from_grid  # noqa: E402

STEP, M = 16, 20


def seeded(full, flow_res, g):
    p0 = np.zeros((g.n, 6)); p0[:, 0] = flow_res["U"].ravel(); p0[:, 3] = flow_res["V"].ravel()
    full.prev = p0
    return full


def agree(r, F, ok):
    e = np.hypot(r["U"] - F["U"], r["V"] - F["V"])[ok]
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(e > 1.0))


def roi_nodes(roi, g):
    if roi is None:
        return np.ones(g.shape, bool)
    return roi[g.Y, g.X]


def pair(name, ref, cur, roi):
    H, W = ref.shape
    g = Grid(H=H, W=W, step=STEP, margin=48)
    inroi = roi_nodes(roi, g)
    fl = OpticalFlow(ref, g, "dis")(cur)
    t0 = time.perf_counter()
    F = seeded(FullDIC(ref, g, M=M, warm=True), fl, g)(cur)
    F["ms"] = (time.perf_counter() - t0) * 1e3
    ok = inroi & (F["zncc"] >= np.quantile(F["zncc"][inroi], 0.1))
    cold = FullDIC(ref, g, M=M, warm=False, radius=12)(cur)
    ours = AdaptiveGPDIC(ref, g, load_cfg(M=M, M_small=12, flow="first", flow_prior=True, radius=12))(cur)
    ours_raw = AdaptiveGPDIC(ref, g, load_cfg(M=M, M_small=12, flow="first", flow_prior=True, radius=12,
                                              raw_start=True))(cur)
    rows = []
    exx_F = strain_from_grid(F["U"], F["V"], STEP)[0]
    for m, r in (("classical_seeded_ref", F), ("classical_cold", cold), ("dis_flow", fl), ("ours_gp_dic", ours),
                 ("ours_gp_dic_raw_start", ours_raw)):
        a, lost = agree(r, F, ok)
        exx = strain_from_grid(r["U"], r["V"], STEP)[0]
        rows.append(dict(data=name, method=m, nodes=int(ok.sum()), ms=round(r["ms"], 1),
                         frac_subsets=round(r.get("n_subsets", 0) / g.n, 3), agree_px=round(a, 4),
                         frac_off_1px=round(lost, 4),
                         exx_diff_pct=round(float(np.sqrt(np.nanmean((exx - exx_F)[ok] ** 2))) * 100, 3),
                         mean_exx_pct=round(float(np.nanmean(exx[ok])) * 100, 3),
                         mean_eyy_pct=round(float(np.nanmean(strain_from_grid(r["U"], r["V"], STEP)[1][ok])) * 100, 3),
                         ref_zncc_median=round(float(np.median(F["zncc"][inroi])), 3),
                         crack_flag_nodes=int(r["crack"][inroi].sum()) if "crack" in r else np.nan,
                         conf_mean=round(float(r["conf"][ok].mean()), 3) if "conf" in r else np.nan))
        print(rows[-1], flush=True)
    return rows


def sequence(name, frames, roi):
    H, W = frames[0].shape
    g = Grid(H=H, W=W, step=8, margin=24)
    inroi = roi_nodes(roi, g)
    ours = AdaptiveGPDIC(frames[0], g, load_cfg(flow="always", flow_prior=True, raw_start=True))
    fl = OpticalFlow(frames[0], g, "dis")
    full = FullDIC(frames[0], g, M=15, warm=True)
    rows = []
    for n in range(1, len(frames)):
        f = fl(frames[n])
        if n == 1:
            seeded(full, f, g)
        F = full(frames[n])
        ok = inroi & (F["zncc"] >= np.quantile(F["zncc"][inroi], 0.1))
        r = ours(frames[n])
        eF = strain_from_grid(F["U"], F["V"], 8)[1]
        eo = strain_from_grid(r["U"], r["V"], 8)[1]
        a, lost = agree(r, F, ok)
        rows.append(dict(data=name, frame=n, ms_classical=round(F["ms"], 1), ms_ours=round(r["ms"], 1),
                         frac_subsets=round(r["n_subsets"] / g.n, 3), agree_px=round(a, 4), frac_off_1px=lost,
                         eyy_diff_pct=round(float(np.sqrt(np.nanmean((eo - eF)[ok] ** 2))) * 100, 3),
                         eyy_p99_classical_pct=round(float(np.nanpercentile(eF[ok], 99)) * 100, 3),
                         eyy_p99_ours_pct=round(float(np.nanpercentile(eo[ok], 99)) * 100, 3),
                         mean_eyy_classical_pct=round(float(np.nanmean(eF[ok])) * 100, 3),
                         crack_flag_nodes=int(r["crack"][inroi].sum()), conf_mean=round(float(r["conf"][ok].mean()), 3),
                         ref_zncc_min_roi=round(float(np.nanmin(F["zncc"][inroi])), 3)))
        print(rows[-1], flush=True)
    return rows


def main():
    d = Path(sys.argv[1])
    which = sys.argv[2:] or ["crack", "pillar", "hole"]
    rows, seq = [], []
    for name in which:
        z = np.load(d / f"{name}.npz")
        roi = z["roi"] if "roi" in z else None
        if "frames" in z:
            seq += sequence(name, z["frames"], roi)
        else:
            rows += pair(name, z["ref"], z["cur"], roi)
    tag = "_" + "_".join(sys.argv[2:]) if sys.argv[2:] else ""
    for fn, data in ((f"newdata{tag}.csv", rows), (f"newdata_sequence{tag}.csv", seq)):
        if data:
            with open(ROOT / "results" / fn, "w", newline="") as fh:
                w = csv.DictWriter(fh, list(data[0])); w.writeheader(); w.writerows(data)


if __name__ == "__main__":
    main()
