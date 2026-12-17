"""Smoke test: the CLI runs on the bundled sample and writes all outputs; strain is in the right range."""
import csv
from pathlib import Path

import numpy as np

from dic.cli import main


def test_demo(tmp_path):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    rows = list(csv.DictReader(open(tmp_path / "summary.csv")))
    assert len(rows) == 4
    d = np.load(tmp_path / "frame_004.npz")
    for k in ("u_px", "v_px", "u_um", "exx", "eyy", "exy", "e1", "e2", "eeq", "confidence", "crack", "warning"):
        assert k in d.files
    # sample = demo sequence load step 40/40: uniform exx 1 % plus band and crack, so the mean is ~1-2 %
    assert 0.5 < float(rows[-1]["extensometer_pct"]) < 3.0
    assert (tmp_path / "index.html").exists() and (tmp_path / "frame_004.png").exists()
