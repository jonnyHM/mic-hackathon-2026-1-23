"""Command-line tool: live displacement and strain with confidence and early warning.

    aidic run   --ref REF --cur CUR [CUR ...] --out OUT [options]   process images in the given order
    aidic watch --ref REF --dir FOLDER --out OUT [options]          process new images as they appear
    aidic demo  --out OUT                                           run on the bundled synthetic sample

Per frame OUT gets: frame_###.npz (u, v in px and um, exx, eyy, exy, e1, e2, eeq, Green-Lagrange Exx_GL, Eyy_GL,
Exy_GL, confidence, crack, warning maps, node coordinates), frame_###.png (strain, confidence and warnings over the image) and one row in
summary.csv (runtime, subsets, mean strains, virtual extensometer, number of warning regions, first ETA, and the
matching row of the test-machine CSV if --test-data is given).
OUT/index.html shows all frames in a browser (no server needed).
"""
from __future__ import annotations

import argparse
import csv
import html
import time
from pathlib import Path

import numpy as np

IMG_EXT = {".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"}


def load_roi(path, shape, crop_bottom=0):
    """ROI as a binary image (non-zero = inside) or as a polygon: a .csv/.txt file of x,y vertices in px,
    one per line (an optional header line is skipped)."""
    if Path(path).suffix.lower() in (".csv", ".txt"):
        import cv2
        pts = []
        for line in open(path, encoding="utf-8-sig"):
            parts = line.replace(";", ",").replace("\t", ",").split(",")
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue  # header or empty line
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.array(pts)).astype(np.int32)], 1)
        return m > 0
    return load_image(path, crop_bottom) > 0


def load_test_data(path):
    """Test-machine CSV (force, crosshead displacement, timestamp, ...). Rows are matched to images by a
    column named image/file/filename if present, else by order (row n = n-th current image)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(4096); fh.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        rows = list(csv.DictReader(fh, dialect=dialect))
    key = next((c for c in (rows[0].keys() if rows else []) if c.strip().lower() in ("image", "file", "filename")), None)
    return dict(rows=rows, key=key)


def match_test_row(test, name, n):
    rows, key = test["rows"], test["key"]
    if key is not None:
        hit = [r for r in rows if Path(r[key].strip()).name == name]
        r = hit[0] if hit else {}
    else:
        r = rows[n - 1] if n - 1 < len(rows) else {}
    return {f"test_{c.strip()}": v for c, v in r.items() if c != key}


def load_image(path, crop_bottom=0):
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        import tifffile
        a = tifffile.imread(path)
    else:
        import cv2
        a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError(f"cannot read {path}")
    a = np.asarray(a)
    if a.ndim == 3:  # colour or RGBA -> grey
        a = a[..., :3].mean(-1)
    if crop_bottom:
        a = a[:-crop_bottom]
    a = a.astype(np.float32)
    if a.max() > 255:  # 16-bit images: rescale to 0-255 (optical flow works on 8 bit)
        a = (a - a.min()) / (a.max() - a.min() + 1e-9) * 255
    return a


def _overlay(img, out, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gx, gy = out["grid_x"], out["grid_y"]
    ext = [gx[0], gx[-1], gy[-1], gy[0]]
    H, W = img.shape
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    eeq = out["eeq"]
    vmax = max(float(np.nanpercentile(eeq, 99)), 1e-4)
    for a in ax:
        a.imshow(img, cmap="gray", extent=[0, W, H, 0])
        a.set_xticks([]); a.set_yticks([])
    im = ax[0].imshow(eeq * 100, extent=ext, cmap="viridis", alpha=0.75, vmin=0, vmax=vmax * 100)
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="equivalent strain (%)")
    for r in out["warning_regions"]:
        ax[0].add_patch(plt.Circle((gx[0] + r["col"] * (gx[1] - gx[0]), gy[0] + r["row"] * (gy[1] - gy[0])),
                                   radius=3 * (gx[1] - gx[0]) * max(1, np.sqrt(r["size"])), fill=False, color="w", lw=1.5))
    cy, cx = np.nonzero(out["crack"])
    ax[0].scatter(gx[cx], gy[cy], s=6, c="r", marker="s")
    ax[0].set_title(f"{title}: strain, warnings (white), crack flags (red)")
    im = ax[1].imshow(out["confidence"], extent=ext, cmap="magma", alpha=0.8, vmin=0, vmax=1)
    fig.colorbar(im, ax=ax[1], shrink=0.8, label="confidence P(|error| < 0.05 px)")
    ax[1].set_title("confidence")
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def _index(out_dir, rows):
    cells = "".join(f"<tr><td>{html.escape(str(r['frame']))}</td><td>{html.escape(r['image'])}</td>"
                    f"<td>{r['runtime_ms']}</td><td>{r['eeq_mean_pct']}</td><td>{r['warning_regions']}</td>"
                    f"<td><a href='{html.escape(r['png'])}'><img src='{html.escape(r['png'])}' width='420'></a></td></tr>"
                    for r in rows)
    (out_dir / "index.html").write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>aidic results</title><style>"
        "body{font:15px system-ui;margin:24px;color:#111}th,td{padding:6px 10px;border-bottom:1px solid #ddd;"
        "text-align:left;vertical-align:top}th{color:#1c2f6e}</style></head><body><h1>aidic results</h1>"
        "<p>Data per frame: frame_###.npz; table: summary.csv.</p><table><tr><th>frame</th><th>image</th>"
        "<th>ms</th><th>mean eq. strain (%)</th><th>warnings</th><th>maps</th></tr>" + cells + "</table></body></html>")


class Runner:
    def __init__(self, a):
        from .api import LiveDIC
        from .bench import load_cfg
        self.a = a
        self.out = Path(a.out); self.out.mkdir(parents=True, exist_ok=True)
        ref = load_image(a.ref, a.crop_bottom)
        roi = None
        if a.roi:
            roi = load_roi(a.roi, ref.shape, a.crop_bottom)
        self.ref = ref
        self.live = LiveDIC(ref, roi_mask=roi, pixel_size_um=a.pixel_size, mode=a.mode, step=a.step,
                            margin=a.margin, cfg=load_cfg(M=a.subset // 2, M_small=max(a.subset // 4, 6), flow="always", flow_prior=True, raw_start=True),
                            smooth=a.smooth, scan_correct=not a.no_scan_correct)
        self.rows, self.n = [], 0
        self.test = load_test_data(a.test_data) if getattr(a, "test_data", None) else None
        g = self.live.grid
        r0 = g.shape[0] // 2  # virtual extensometer: horizontal gauge across the middle node row
        self.gauge = (r0, g.shape[1] // 5, 4 * g.shape[1] // 5)

    def process(self, path):
        cur = load_image(path, self.a.crop_bottom)
        if cur.shape != self.ref.shape:
            raise ValueError(f"{path}: shape {cur.shape} differs from the reference {self.ref.shape}")
        self.n += 1
        o = self.live(cur)
        k = f"frame_{self.n:03d}"
        np.savez_compressed(self.out / f"{k}.npz", **{key: v for key, v in o.items() if isinstance(v, np.ndarray)})
        _overlay(cur, o, self.out / f"{k}.png", f"{Path(path).name}")
        g = self.live.grid
        r0, ca, cb = self.gauge
        L0 = g.xs[cb] - g.xs[ca]
        ext = ((g.xs[cb] + o["u_px"][r0, cb]) - (g.xs[ca] + o["u_px"][r0, ca])) / L0 - 1
        eta = o["eta_frames"][np.isfinite(o["eta_frames"])]
        row = dict(frame=self.n, image=Path(path).name, runtime_ms=round(o["runtime_ms"], 1),
                   subsets=int(o["n_subsets"]), exx_mean_pct=round(float(np.nanmean(o["exx"])) * 100, 4),
                   eyy_mean_pct=round(float(np.nanmean(o["eyy"])) * 100, 4),
                   eeq_mean_pct=round(float(np.nanmean(o["eeq"])) * 100, 4),
                   eeq_max_pct=round(float(np.nanmax(o["eeq"])) * 100, 4),
                   extensometer_pct=round(float(ext) * 100, 4), confidence_mean=round(float(np.nanmean(o["confidence"])), 3),
                   warning_regions=len(o["warning_regions"]), crack_nodes=int(o["crack"].sum()),
                   exx_GL_mean_pct=round(float(np.nanmean(o["Exx_GL"])) * 100, 4),
                   min_eta_frames=(float(eta.min()) if eta.size else ""), png=f"{k}.png")
        if self.test is not None:  # force / crosshead / timestamp row of this image
            row.update(match_test_row(self.test, Path(path).name, self.n))
        self.rows.append(row)
        with open(self.out / "summary.csv", "w", newline="") as fh:
            cols = list(dict.fromkeys(c for r in self.rows for c in r))
            w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(self.rows)
        _index(self.out, self.rows)
        print(f"{k} {Path(path).name}: {row['runtime_ms']} ms, eq. strain mean {row['eeq_mean_pct']} %, "
              f"{row['warning_regions']} warning region(s), {row['crack_nodes']} crack node(s)", flush=True)
        return o


def _common(p):
    p.add_argument("--ref", required=True, help="reference image (tif, png, bmp, jpg)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--pixel-size", type=float, default=1.0, help="um per pixel (default 1)")
    p.add_argument("--roi", default=None, help="ROI: mask image (non-zero = inside, same size as the images) "
                                                 "or polygon .csv/.txt with x,y vertices in px")
    p.add_argument("--test-data", default=None, help="test-machine CSV (force, crosshead, timestamp, ...); joined to "
                                                       "summary.csv by an image/file column, else by row order")
    p.add_argument("--mode", choices=["auto", "reference", "incremental"], default="auto",
                   help="auto (default): new reference when the median strain since the reference exceeds 5 %% or correlation drops by 0.05; reference: every image vs REF; incremental: re-reference every 10 images")
    p.add_argument("--step", type=int, default=16, help="node spacing in px (default 16)")
    p.add_argument("--subset", type=int, default=31, help="subset size in px (odd, default 31)")
    p.add_argument("--margin", type=int, default=None, help="border without nodes, px (default: subset + 12)")
    p.add_argument("--smooth", type=float, default=0.0,
                   help="Gaussian pre-smoothing sigma in px for noisy images (1 helped the 2500x example)")
    p.add_argument("--crop-bottom", type=int, default=0, help="rows to cut at the bottom (SEM info bar)")
    p.add_argument("--no-scan-correct", action="store_true", help="switch off the SEM row-shift correction")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aidic", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run", help="process images in the given order"); _common(pr)
    pr.add_argument("--cur", nargs="+", required=True, help="current images, in load order")
    pw = sub.add_parser("watch", help="process new images in a folder as they appear"); _common(pw)
    pw.add_argument("--dir", required=True, help="folder the microscope writes to")
    pw.add_argument("--poll", type=float, default=2.0, help="seconds between checks")
    pd = sub.add_parser("demo", help="run on the bundled synthetic sample")
    pd.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        d = Path(__file__).resolve().parent / "resources" / "sample"
        return main(["run", "--ref", str(d / "ref.png"), "--cur", *sorted(str(p) for p in d.glob("cur_*.png")),
                     "--out", a.out, "--step", "8", "--pixel-size", "0.5"])
    if a.margin is None:
        a.margin = a.subset + 12
    run = Runner(a)
    if a.cmd == "run":
        for p in a.cur:
            run.process(p)
    else:
        seen = {Path(a.ref).resolve()}
        print(f"watching {a.dir} (Ctrl+C to stop)", flush=True)
        try:
            while True:
                new = sorted((p for p in Path(a.dir).iterdir() if p.suffix.lower() in IMG_EXT
                              and p.resolve() not in seen), key=lambda p: p.stat().st_mtime)
                for p in new:
                    s0 = p.stat().st_size; time.sleep(0.5)
                    if p.stat().st_size != s0:  # still being written
                        continue
                    seen.add(p.resolve())
                    try:
                        run.process(p)
                    except Exception as e:  # keep watching after a bad file
                        print(f"skipped {p.name}: {e}", flush=True)
                time.sleep(a.poll)
        except KeyboardInterrupt:
            print("stopped", flush=True)
    print(f"results: {Path(a.out).resolve() / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
