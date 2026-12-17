"""Download the open real-data test set: Smith et al., Ultramicroscopy 280 (2026) 114244, data on Zenodo
(doi 10.5281/zenodo.16633511, CC BY 4.0), case study 1 (Ti alloy, nano-speckle HRDIC, BSE, 2048 x 2048 px).
Reads only the needed TIFs out of the 4.5 GB zip with HTTP range requests (pip install remotezip).
Default: held-out test fields 5_5, 2_6, 9_5 at all load steps (about 95 MB) -> data/real/smith2026/stepNN_F55.tif ...
--textures: step 0 of six other fields (training textures) -> data/real/smith2026_textures/.
Zenodo sometimes answers 504; the script retries and skips files that are already there."""
import argparse
import re
import time
from pathlib import Path

from remotezip import RemoteZip

URL = ("https://zenodo.org/api/records/16633511/files/Case%20study%201%20Slip%20activation%20in%20a%20titanium%20alloy"
       "%20during%20elastic-plastic%20transition.zip/content")
ROOT = Path(__file__).resolve().parents[1]
TEST_FIELDS = ["5_5", "2_6", "9_5"]
TEX_FIELDS = ["1_1", "1_10", "3_3", "3_8", "8_2", "8_9"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", action="store_true")
    a = ap.parse_args()
    out = ROOT / "data" / "real" / ("smith2026_textures" if a.textures else "smith2026")
    out.mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL, headers={"User-Agent": "Mozilla/5.0 (research data download)"}) as z:
        for name in z.namelist():
            m = re.search(r"/BSE/Step_(\d+)/Field_(\d+_\d+)\.tif$", name)
            if not m:
                continue
            step, field = int(m.group(1)), m.group(2)
            if a.textures:
                if step != 0 or field not in TEX_FIELDS:
                    continue
                dst = out / f"smith2026_step0_F{field}.tif"
            else:
                if field not in TEST_FIELDS or step == 74:  # step 74 has no Field_5_5
                    continue
                dst = out / f"step{step:02d}_F{field.replace('_', '')}.tif"
            if dst.exists() and dst.stat().st_size > 0:
                continue
            for k in range(5):
                try:
                    dst.write_bytes(z.read(name)); print("ok", dst.name, flush=True); break
                except Exception as e:  # noqa: BLE001
                    print("retry", dst.name, type(e).__name__, flush=True); time.sleep(10 * (k + 1))


if __name__ == "__main__":
    main()
