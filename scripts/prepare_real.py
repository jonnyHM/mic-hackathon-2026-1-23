"""Builds data/real/ for network training from your own copies of the images (never committed).
python scripts/prepare_real.py --ref1000 REF_1000x.tif --ref2500 REF_2500x.bmp [--extra DIR]
- ref1000: reference image of the 1000x Saarland pair (3072 x 2304 TIF; the info bar below row 2050 is cut).
- ref2500: reference image of the 2500x Saarland pair (2048 x 1536 BMP).
- extra: folder with your own SEM images (copied to data/real/jonathan/, used as extra training textures).
Only the reference images are used for training (the npz 'cur' entry is a copy so other scripts still load)."""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def grey(path):
    return np.asarray(Image.open(path).convert("L"))


ap = argparse.ArgumentParser()
ap.add_argument("--ref1000", required=True)
ap.add_argument("--ref2500", required=True)
ap.add_argument("--extra", default="")
a = ap.parse_args()
out = ROOT / "data" / "real"; out.mkdir(parents=True, exist_ok=True)
r1 = grey(a.ref1000)[:2050]
r2 = grey(a.ref2500)
if r1.shape != (2050, 3072) or r2.shape != (1536, 2048):
    sys.exit(f"unexpected sizes {r1.shape} {r2.shape}: check that the 1000x TIF and the 2500x BMP were given")
np.savez_compressed(out / "sem1000x.npz", ref=r1, cur=r1)
np.savez_compressed(out / "x2500.npz", ref=r2, cur=r2)
n = 0
if a.extra:
    dst = out / "jonathan"; dst.mkdir(exist_ok=True)
    for f in Path(a.extra).iterdir():
        if f.suffix.lower() in (".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"):
            shutil.copy(f, dst / f.name); n += 1
print("wrote", out / "sem1000x.npz", out / "x2500.npz", "and", n, "extra images")
