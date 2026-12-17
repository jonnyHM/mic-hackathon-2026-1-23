"""SEM-like synthetic test sequences matched to the statistics of the two real example images.
python scripts/make_realistic.py  (needs data/real/sem1000x.npz and x2500.npz, see README)
-> data/realistic/sem1000x_like.npz, x2500_like.npz (+ .json params), figures/realistic_vs_real.png (local only).
Noise levels are ESTIMATED from the real images (robust sigma of horizontal pixel differences / sqrt 2, which
also contains fine texture, so they are upper bounds): 1000x 7.3 grey levels; 2500x reference 18.9, current 11.5
(results/x2500_diagnosis.json)."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.realistic import make_realistic, spectrum_stats  # noqa: E402
from dic.synth import SeqParams  # noqa: E402

out = ROOT / "data" / "realistic"; out.mkdir(parents=True, exist_ok=True)
common = dict(n_frames=6, EXX_MAX=0.01, BAND_PEAK=0.08, CRACK_T0=0.6, CRACK_LEN=0.35, DRIFT_STEP=2.0,
              scan_wave=0.3, scan_jitter=0.1, gain_drift=0.0, offset_drift=0.0, noise=0.0)
CASES = {
    "sem1000x_like": dict(src="sem1000x", crop=244, noise=(7.3, 7.3),
                          p=dict(H=2060, W=3072, BAND_W=40.0, CRACK_OPEN=8.0, CRACK_DECAY=200.0, seed=300,
                                 weak_spots=((0.75, 0.25, 40.0, 0.02, 0.2),), **common)),
    "x2500_like": dict(src="x2500", crop=0, noise=(18.9, 11.5),
                       p=dict(H=1536, W=2048, BAND_W=30.0, CRACK_OPEN=8.0, CRACK_DECAY=150.0, seed=301,
                              weak_spots=((0.75, 0.25, 30.0, 0.02, 0.2),), **common)),
}
for name, c in CASES.items():
    d = np.load(ROOT / "data" / "real" / f"{c['src']}.npz")
    ref = d["ref"][:-c["crop"]] if c["crop"] else d["ref"]
    st = spectrum_stats(ref)
    p = SeqParams(**c["p"])
    frames = make_realistic(st, p, *c["noise"])
    np.savez_compressed(out / f"{name}.npz", frames=frames)
    dd = {k: v for k, v in asdict(p).items() if k != "drift"}; dd["drift"] = p.drift.tolist()
    dd["noise_grey"] = c["noise"]
    (out / f"{name}.json").write_text(json.dumps(dd, indent=1))
    print("wrote", name, frames.shape, flush=True)
