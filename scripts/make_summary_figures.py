"""Figures for the 2-page summary (all from the synthetic held-out test set and committed result tables).

  figures/summary_workflow.png   - the six steps, each illustrated on held-out case T13 (precursor crack)
  figures/summary_timing.png     - time per image and error: classical DIC, ours, ours with the network
  figures/summary_crack.png      - first image, last image, last image with shear strain and region of interest

Run: python scripts/make_summary_figures.py   (about 1 min on 4 CPU cores)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.api import LiveDIC  # noqa: E402
from dic.fields import scan_row_offsets  # noqa: E402

NAVY, GREY, LIGHT, RED = "#1f3a68", "#7f7f7f", "#9fb3d1", "#c0392b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
OUT = ROOT / "figures"
CASE = "T13_precursor_crack"


def run_case():
    z = np.load(ROOT / "data" / "testset" / f"{CASE}.npz")
    meta = json.loads((ROOT / "data" / "testset" / f"{CASE}.json").read_text())
    frames = z["frames"].astype(np.float32)
    live = LiveDIC(frames[0])
    rows, keep = [], {}
    for k in range(1, len(frames)):
        r = live(frames[k])
        rows.append(dict(frame=k, warn=bool(r["warning"].any()), crack=bool(r["crack"].any()),
                         ms=r["runtime_ms"], measured=float(r["measured"].mean())))
        if k in (5, len(frames) - 1):
            keep[k] = dict(r, stages=live.last_stages)
    return frames, meta, pd.DataFrame(rows), keep, live.grid


def roi_box(r, grid, margin=2):
    m = r["warning"] | r["crack"]
    if not m.any():
        return None
    iy, ix = np.where(m)
    y0, y1 = max(iy.min() - margin, 0), min(iy.max() + margin, m.shape[0] - 1)
    x0, x1 = max(ix.min() - margin, 0), min(ix.max() + margin, m.shape[1] - 1)
    return grid.xs[x0], grid.ys[y0], grid.xs[x1] - grid.xs[x0], grid.ys[y1] - grid.ys[y0]


def extent(grid):
    s = grid.step / 2
    return (grid.xs[0] - s, grid.xs[-1] + s, grid.ys[-1] + s, grid.ys[0] - s)


def workflow(frames, keep, grid, first_warn, crack_open):
    k = max(keep)
    r, r5 = keep[k], keep[5]
    img = frames[k]
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.75))
    axs = axs.reshape(2, 3)
    t = [("1 Flow + GP", "first guess"), ("2 Scan lines", "row offset (px)"),
         ("3 Correlate", f"{100 * r5['measured'].mean():.0f} % of points"), ("4 Strain", "equivalent strain"),
         ("5 Warning", f"alarm image {first_warn}"), ("6 Region", "region of interest")]
    ex = extent(grid)
    a = axs[0, 0]
    a.imshow(frames[5], cmap="gray")
    s = 6
    a.quiver(grid.X[::s, ::s], grid.Y[::s, ::s], r5["u_px"][::s, ::s], -r5["v_px"][::s, ::s], color="cyan",
             scale=8, width=0.012)
    a = axs[0, 1]
    z8 = np.load(ROOT / "data" / "testset" / "T08_sem_drift_scan.npz")["frames"].astype(np.float32)
    l8 = LiveDIC(z8[0], scan_correct=False)
    r8 = l8(z8[5])
    du = scan_row_offsets(np.nan_to_num(r8["u_px"]))
    a.plot(du, l8.grid.ys, color=NAVY)
    a.axvline(0, color=GREY, lw=0.8)
    a.invert_yaxis(); a.set_xlabel("row offset (px)", fontsize=7); a.set_ylabel("row (px)", fontsize=7); a.tick_params(labelsize=6)
    a = axs[0, 2]
    a.imshow(frames[5], cmap="gray")
    yy, xx = np.where(r5["measured"])
    a.plot(grid.xs[xx], grid.ys[yy], ".", color="yellow", ms=0.8)
    a = axs[1, 0]
    a.imshow(img, cmap="gray")
    im = a.imshow(100 * r["eeq"], extent=ex, cmap="viridis", alpha=0.8, vmin=0, vmax=np.nanpercentile(100 * r["eeq"], 99))
    a = axs[1, 1]
    a.imshow(img, cmap="gray")
    im = a.imshow(r["warning_z"], extent=ex, cmap="Reds", alpha=0.7, vmin=0, vmax=8)
    a = axs[1, 2]
    a.imshow(img, cmap="gray")
    b = roi_box(r, grid)
    if b:
        a.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec=RED, lw=2))
    for a, (h, d) in zip(axs.flat, t):
        a.set_title(h, fontsize=8, fontweight="bold", loc="left")
        if a is not axs[0, 1]:
            a.set_xlabel(d, fontsize=7)
        if a is not axs[0, 1]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "summary_workflow.png", dpi=220); plt.close(fig)


def timing():
    rep = pd.read_csv(ROOT / "results" / "replicates_ci.csv")
    rep = rep[~rep.case.str.startswith(("T10", "T15"))]
    g = rep.groupby("method")
    ms = {m: g.get_group(m).ms.mean() for m in ("full_dic_warm_scan", "gp_dic_flowprior_raw_scan", "ai_dic_scan")}
    err = {m: g.get_group(m).disp_rmse_all.mean() for m in ms}
    n = g.get_group("full_dic_warm_scan").case.nunique()
    o = pd.read_csv(ROOT / "results" / "testset_summary_netcmp_gpu_ai_dic_scan.csv")
    u = pd.read_csv(ROOT / "results" / "testset_summary_netcmp_gpu_ai_dic_gpu_scan.csv")
    o, u = o[~o.case.str.startswith("T10")], u[~u.case.str.startswith("T10")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 1.55), gridspec_kw=dict(width_ratios=[1.25, 1]))
    lab = ["Classical DIC", "Ours, no network", "Ours, network"]
    v = [ms["full_dic_warm_scan"], ms["gp_dic_flowprior_raw_scan"], ms["ai_dic_scan"]]
    y = np.arange(3)[::-1]
    a1.barh(y, v, color=[LIGHT, NAVY, NAVY])
    for yi, vi in zip(y, v):
        a1.text(vi + 25, yi, f"{vi:.0f} ms", va="center", fontsize=8)
    a1.set_yticks(y, lab, fontsize=7.5); a1.set_xlim(0, max(v) * 1.25)
    a1.set_xlabel(f"time per 512 px image (ms), {n} held-out cases", fontsize=8)
    # classical DIC on the same 14 cases and the same seed (single run, results/testset_summary_final_T*.csv)
    c = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results").glob("testset_summary_final_T*.csv"))])
    c = c[(c.method == "full_dic_warm_scan") & c.case.isin(o.case)]
    assert c.case.nunique() == o.case.nunique(), "classical DIC rows missing"
    e = [c.disp_rmse_all.mean(), o.disp_rmse_all.mean(), u.disp_rmse_all.mean()]
    a2.bar([0, 1, 2], e, color=[LIGHT, LIGHT, NAVY], hatch=["", "//", ""], edgecolor="white", width=0.6)
    for x, vi in zip([0, 1, 2], e):
        a2.text(x, vi + 0.001, f"{vi:.3f}", ha="center", fontsize=7.5)
    a2.set_xticks([0, 1, 2], ["classical\nDIC", "network\nbefore", "network\nafter training"], fontsize=7)
    a2.set_ylabel("error (px)", fontsize=8); a2.set_ylim(0, 0.065)
    a2.set_title(f"Error, {o.case.nunique()} held-out cases", fontsize=8, loc="left")
    fig.text(0.01, 0.01, "4-core CPU, Python. Left: results/replicates_ci.csv (3 seeds; network 1 seed). Right: one run, seed 0, without T10.",
             fontsize=6.3, color=GREY)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "summary_timing.png", dpi=220); plt.close(fig)
    return ms, err, o.disp_rmse_all.mean(), u.disp_rmse_all.mean()


def crack(frames, keep, grid):
    k = max(keep); r = keep[k]
    y0, y1, x0, x1 = 0, 272, 20, 292  # crop around the crack (pixels)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 1.8))
    for a, f in zip(axs, (frames[0], frames[k], frames[k])):
        a.imshow(f, cmap="gray"); a.set_xlim(x0, x1); a.set_ylim(y1, y0)
    axs[0].set_title("First image (reference)", fontsize=8.5, loc="left")
    axs[1].set_title(f"Image {k}: crack open", fontsize=8.5, loc="left")
    v = np.nanpercentile(np.abs(100 * r["exy"]), 99)
    im = axs[2].imshow(100 * r["exy"], extent=extent(grid), cmap="RdBu_r", vmin=-v, vmax=v, alpha=0.8)
    b = roi_box(r, grid)
    if b:
        axs[2].add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec="k", lw=2))
    axs[2].set_title("Shear strain + region of interest", fontsize=8.5, loc="left")
    cb = fig.colorbar(im, ax=axs[2], fraction=0.046, pad=0.02); cb.set_label("shear strain exy (%)")
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.subplots_adjust(wspace=0.55)
    for a, b, txt in ((axs[0], axs[1], "stretching the material\nduring record"), (axs[1], axs[2], "AIDIC\nprocess")):
        x0, x1 = a.get_position().x1 + 0.006, b.get_position().x0 - 0.006
        y = (a.get_position().y0 + a.get_position().y1) / 2
        fig.add_artist(matplotlib.patches.FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                                                          arrowstyle="-|>", mutation_scale=12, color=NAVY, lw=1.6))
        fig.text((x0 + x1) / 2, y + 0.05, txt, ha="center", va="bottom", fontsize=6.8, color=NAVY)
    fig.text(0.01, 0.01, f"Held-out synthetic case {CASE}, top-left 272 x 272 px of the 512 px image. Source: scripts/make_summary_figures.py", fontsize=6.3, color=GREY)
    fig.savefig(OUT / "summary_crack.png", dpi=220); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    frames, meta, df, keep, grid = run_case()
    first_warn = int(df.frame[df.warn].min()) if df.warn.any() else None
    crack_open = int(np.ceil(meta["CRACK_T0"] * (len(frames) - 1)))
    workflow(frames, keep, grid, first_warn, crack_open)
    ms, err, e0, e1 = timing()
    crack(frames, keep, grid)
    print(dict(first_warn=first_warn, crack_open=crack_open, first_crack_flag=int(df.frame[df.crack].min()) if df.crack.any() else None,
               ms=ms, err=err, net_before=e0, net_after=e1, mean_ms_case=df.ms.mean(), measured_img5=float(keep[5]["measured"].mean())))


if __name__ == "__main__":
    main()
