"""Render the held-out test set: python scripts/make_testset.py [OUT_DIR] [case ...]
Default OUT_DIR = data/testset. Writes <case>.npz (frames uint8 (F, H, W); grid gt_u, gt_v, gt_exx, gt_eyy,
gt_exy float32 (F, h, w) on the 8 px node grid; grid_x, grid_y) and <case>.json (all SeqParams values)."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.fields import Grid  # noqa: E402
from dic.synth import displacement, gt_strain, make_sequence  # noqa: E402
from dic.testset import CASES, case_params  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "testset"
out.mkdir(parents=True, exist_ok=True)
rep = int(__import__("os").environ.get("REP", "0"))  # REP=1,2,3: replicates with new seeds (see case_params)
names = sys.argv[2:] or list(CASES)
g = Grid()
X, Y = g.X.astype(float), g.Y.astype(float)
for name in names:
    p = case_params(name, rep)
    frames, p = make_sequence(p)
    gt = {k: [] for k in ("u", "v", "exx", "eyy", "exy")}
    for n in range(p.n_frames):
        u, v = displacement(X, Y, n, p)
        exx, eyy, exy = gt_strain(X, Y, n, p)
        for k, a in zip(gt, (u, v, exx, eyy, exy)):
            gt[k].append(a.astype(np.float32))
    np.savez_compressed(out / f"{name}.npz", frames=frames, grid_x=g.xs, grid_y=g.ys,
                        **{f"gt_{k}": np.stack(v) for k, v in gt.items()})
    d = {k: v for k, v in asdict(p).items() if k != "drift"}
    d["drift"] = p.drift.tolist()
    d["description"] = CASES[name][0]
    (out / f"{name}.json").write_text(json.dumps(d, indent=1))
    print("wrote", name, flush=True)
