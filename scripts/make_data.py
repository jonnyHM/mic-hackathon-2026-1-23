"""Render the synthetic load sequences (test: seed 0, calibration: seed 1) to data/seq_seed{N}.npz."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dic.synth import make_sequence, params_for  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
for seed in [int(s) for s in (sys.argv[1:] or ["0", "1"])]:
    frames, p = make_sequence(params_for(seed), verbose=True)
    np.savez_compressed(OUT / f"seq_seed{seed}.npz", frames=frames, drift=p.drift)
    print(f"seed {seed}: {frames.shape} saved")
