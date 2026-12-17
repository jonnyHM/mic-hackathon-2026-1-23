"""Render the demo sequence to data/demo_seq.npz (see dic.testset.DEMO)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.synth import make_sequence  # noqa: E402
from dic.testset import demo_params  # noqa: E402

frames, p = make_sequence(demo_params())
np.savez_compressed(ROOT / "data" / "demo_seq.npz", frames=frames, drift=p.drift)
print("wrote demo_seq", frames.shape)
