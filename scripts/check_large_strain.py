"""Visual sanity check of the large-strain data: one generated training pair (speckle only, --large-strain) and
the held-out case T10 (15 % strain). Shows reference, deformed image, true u, v and true exx = du/dx.
Writes figures/check_large_strain.png."""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["AIDIC_LARGE_STRAIN"] = "1.0"
from dic import learn  # noqa: E402

for seed in range(200):  # first seed with |exx| > 10 %
    rng = np.random.default_rng(seed)
    I0, In, u, v = learn.make_pair(rng, None, crack_gap=True, sem_aug=False)
    exx = np.gradient(u, axis=1)
    if abs(np.median(exx)) > 0.10:
        break
d = np.load(ROOT / "data" / "testset" / "T10_large_deformation.npz")
F = d["frames"]; k = F.shape[0] - 1
rows = [("Training pair (seed %d, 96 px patch)" % seed, I0, In, u, v, exx, None),
        ("Held-out T10, image 0 vs image %d (512 px)" % k, F[0], F[k], d["gt_u"][k], d["gt_v"][k], d["gt_exx"][k],
         (d["grid_x"], d["grid_y"]))]
fig, ax = plt.subplots(2, 5, figsize=(16, 6.6), constrained_layout=True)
for r, (title, a, b, U, V, E, grid) in enumerate(rows):
    ax[r, 0].imshow(a, cmap="gray"); ax[r, 0].set_title("reference")
    ax[r, 1].imshow(b, cmap="gray"); ax[r, 1].set_title("deformed")
    ext = None if grid is None else [grid[0][0], grid[0][-1], grid[1][-1], grid[1][0]]
    for c, (F_, name, unit, cm) in enumerate([(U, "true u", "px", "RdBu_r"), (V, "true v", "px", "RdBu_r"),
                                               (E * 100, "true exx", "%", "viridis")]):
        m = np.abs(F_).max() if cm == "RdBu_r" else None
        im = ax[r, 2 + c].imshow(F_, cmap=cm, extent=ext, vmin=-m if m else None, vmax=m)
        ax[r, 2 + c].set_title(f"{name} (median {np.median(F_):.2f} {unit})")
        fig.colorbar(im, ax=ax[r, 2 + c], shrink=0.8, label=f"{name} ({unit})")
    for a_ in ax[r]:
        a_.set_xlabel("x (px)"); a_.set_ylabel("y (px)")
    ax[r, 0].annotate(title, (0, 1.18), xycoords="axes fraction", fontsize=12, fontweight="bold")
out = ROOT / "figures" / "check_large_strain.png"; out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=110)
print(seed, "median exx train %.3f eyy %.3f | T10 exx %.3f eyy %.3f" % (np.median(exx), np.median(np.gradient(v, axis=0)),
      np.median(d["gt_exx"][k]), np.median(d["gt_eyy"][k])))
