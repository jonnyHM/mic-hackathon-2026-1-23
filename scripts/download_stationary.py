"""Download 11 stationary camera images (Set 3, camera 0, Image_0139..0149_0.tiff, about 30 MB) from Zenodo record
13375616 (CC BY 4.0) into data/real/stationary/ with HTTP range requests (pip install remotezip). Retries on 504."""
import os
import re
import time
from pathlib import Path

from remotezip import RemoteZip

URL = "https://zenodo.org/api/records/13375616/files/Repository.zip/content"
OUT = Path(__file__).resolve().parents[1] / "data" / "real" / "stationary"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        try:
            with RemoteZip(URL, headers={"User-Agent": "Mozilla/5.0 (research data download)"}) as z:
                names = sorted(i.filename for i in z.infolist() if re.match(r"Set 3/Image_\d+_0\.tiff$", i.filename))[:11]
                for n in names:
                    p = OUT / n.split("/")[-1]
                    if p.exists() and os.path.getsize(p) > 1e6:
                        continue
                    p.write_bytes(z.read(n)); print("got", p, flush=True)
            return
        except Exception as e:  # Zenodo answers 504 at times
            print("retry:", e); time.sleep(10)


if __name__ == "__main__":
    main()
