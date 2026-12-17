"""Write a speckle-only training set of image pairs with exact ground truth (the generator used for the
network, without the real-texture crops, which come from the challenge owners' images and are not published).
python scripts/make_trainset.py [N=4000] [seed=30000] -> data/trainset_speckle_part1.npz, _part2.npz (2000 pairs each, under the 100 MB GitHub file limit)
Arrays: I0, In uint8 (N, 96, 96); u, v float16 (N, 96, 96) displacement in px at I0 pixels (In(x+u) = I0(x)).
Training used seeds 10000-10011 (+ real-texture crops); this file uses other seeds by default."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.learn import make_pair  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
rng = np.random.default_rng(seed)
I0, In, U, V = [], [], [], []
for i in range(N):
    a, b, u, v = make_pair(rng, None)
    I0.append(a); In.append(b); U.append(u.astype(np.float16)); V.append(v.astype(np.float16))
I0, In, U, V = map(np.stack, (I0, In, U, V))
half = (N + 1) // 2
for i, s in enumerate((slice(0, half), slice(half, N))):
    np.savez_compressed(ROOT / "data" / f"trainset_speckle_part{i + 1}.npz", I0=I0[s], In=In[s], u=U[s], v=V[s], seed=seed)
print("wrote", N)
