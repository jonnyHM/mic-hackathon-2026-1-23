"""Processing scheme as implemented (dic/api.py LiveDIC + dic/adaptive.py), drawn with matplotlib.
python scripts/make_scheme.py -> figures/processing_scheme.png and .svg
Times: MEASURED per frame on 512 x 512 px synthetic test case T04, 4-core CPU, Python (results/robustness_table.md),
except the warning and scan steps (timed on a 57 x 57 node grid)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAVY, RED, GREY, INK = "#1c2f6e", "#e3120b", "#eef1f8", "#111111"

fig, ax = plt.subplots(figsize=(15, 8.6))
ax.set_xlim(0, 15); ax.set_ylim(0, 8.6); ax.axis("off")


def box(x, y, w, h, title, body, t=None, fc=GREY, ec=NAVY, tc=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.6))
    ax.text(x + 0.15, y + h - 0.22, title, ha="left", va="top", fontsize=11.5, weight="bold", color=tc)
    ax.text(x + 0.15, y + h - 0.6, body, ha="left", va="top", fontsize=9.2, color=INK, linespacing=1.35)
    if t:
        ax.text(x + w - 0.12, y + 0.12, t, ha="right", va="bottom", fontsize=9, color=RED, weight="bold")


def arrow(x0, y0, x1, y1, color=NAVY, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=color, lw=1.6,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


ax.text(0.2, 8.35, "Live DIC with uncertainty: processing per new image", fontsize=17, weight="bold", color=INK)
ax.text(0.2, 7.98, "red = measured time per frame (512 x 512 px, 4-core CPU, Python); full DIC on the same frame: 1465 ms",
        fontsize=9.5, color="#555")

# row 1
box(0.2, 5.6, 2.6, 2.0, "1  Inputs", "reference image\ncurrent image\nROI mask, pixel size (um)\nprevious result\nmode: reference / incremental")
box(3.2, 5.6, 2.6, 2.0, "2  Pre-processing", "optional Gaussian smoothing\n(noisy images)\ncrop SEM info bar\nglobal shift (phase corr.)")
box(6.2, 5.6, 2.9, 2.0, "3  Prior field", "previous result + global shift\noptional: DIS optical flow\n(change gating)\nGP from earlier frames", "DIS 18 ms")
box(9.5, 5.6, 2.6, 2.0, "4  Stage 1: measure", "coarse lattice (1 in 4)\n+ 'where it moved'\n  (noise-adaptive threshold)\n+ suspects from step 9\nIC-GN + ZNCC")
box(12.4, 5.6, 2.4, 2.0, "5  GP across nodes", "affine trend +\nshort + long kernel\nmean + variance\nat every node")
# row 2
box(12.4, 2.9, 2.4, 2.2, "6  Stages 2-3", "IC-GN where GP\nvariance is highest\n(10 % budget)\nsmall subsets where\nstrain gradient is high")
box(9.5, 2.9, 2.6, 2.2, "7  Fallback", "full classical DIC\naround low-ZNCC nodes\n(warm, then cold search)\n-> crack flag", fc="#fdecea", ec=RED, tc=RED)
box(6.2, 2.9, 2.9, 2.2, "8  Field + confidence", "SEM row-shift correction\nstrain: plane fit 5 x 5 nodes\nexx, eyy, exy, e1, e2, von Mises\nconfidence = P(|err| < 0.05 px)\n(conformal-calibrated sigma)", "0.6 ms (row shift)")
box(3.2, 2.9, 2.6, 2.2, "9  Early warning", "strain excess vs specimen\nmedian, / sigma (z-score)\nCUSUM over frames\nquadratic forecast:\nETA to 2 % excess", "5.5 ms")
box(0.2, 2.9, 2.6, 2.2, "10  Outputs", "u, v (px, um), strains\nconfidence 0-1\ncrack flags, warning regions\nETA, runtime, subsets used\nvirtual extensometer")
ax.text(12.15, 2.55, "steps 4-7 (GP-DIC): 665 ms, 36 % of subsets", fontsize=9.5, color=RED, weight="bold", ha="center")
# row 3: actions
box(0.2, 0.25, 4.6, 1.95, "Actions for the operator / SEM", "stop the test before the crack (forecast ETA)\nzoom into the warning region (ROI)\nre-scan flagged rows with more line averaging\n(simulated: ~72 % less scan time, ESTIMATED)",
    fc="#ffffff")
box(5.3, 0.25, 4.6, 1.95, "Alternative field: trained network", "U-Net on reference, DIS-warped current, difference\n-> residual flow + log-variance per pixel\nbest in bands and crack zones (0.06 vs 0.14 px)\n~250-400 ms; not yet fused into steps 4-7", fc="#ffffff")
box(10.4, 0.25, 4.4, 1.95, "Same uncertainty map decides", "where to compute (steps 4-7)\nwhere to look (step 9)\nwhere to re-scan (actions)", fc="#ffffff")

for (x0, y0, x1, y1) in [(2.8, 6.6, 3.2, 6.6), (5.8, 6.6, 6.2, 6.6), (9.1, 6.6, 9.5, 6.6), (12.1, 6.6, 12.4, 6.6),
                         (13.6, 5.6, 13.6, 5.1), (12.4, 4.0, 12.1, 4.0), (9.5, 4.0, 9.1, 4.0), (6.2, 4.0, 5.8, 4.0),
                         (3.2, 4.0, 2.8, 4.0), (1.5, 2.9, 1.5, 2.2)]:
    arrow(x0, y0, x1, y1)
ax.plot([4.5, 4.5, 10.8], [5.1, 5.35, 5.35], color=RED, ls="--", lw=1.6)
arrow(10.8, 5.35, 10.8, 5.6, color=RED)
ax.text(4.65, 5.4, "feedback: measure suspects next frame", fontsize=9, color=RED)
arrow(13.6, 7.6, 7.6, 7.62, color=NAVY, ls=":", rad=0.18)
ax.text(10.6, 7.72, "result becomes the prior of the next frame", fontsize=9, color=NAVY, ha="center")

for ext in ("png", "svg"):
    fig.savefig(ROOT / "figures" / f"processing_scheme.{ext}", dpi=150, bbox_inches="tight", facecolor="white")
print("ok")
