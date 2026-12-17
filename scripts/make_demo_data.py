"""Run the live pipeline (LiveDIC = adaptive GP-DIC + early warning) and full DIC on the demo sequence and
write demo/data.json for demo/index.html. All per-frame numbers in the file are MEASURED on this machine."""
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.api import LiveDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.fields import FullDIC, equivalent_strain, strain_from_grid  # noqa: E402
from dic.icgn import global_shift  # noqa: E402
from dic.synth import displacement, gt_strain, load_of  # noqa: E402
from dic.testset import demo_params  # noqa: E402

EMAX = 0.06  # colour scale of the strain maps (equivalent strain 0..6 %)


def q(a, lo, hi):
    a = np.nan_to_num((a - lo) / (hi - lo), nan=0.0)
    return base64.b64encode(np.clip(a * 255, 0, 255).astype(np.uint8).tobytes()).decode()


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).astype(np.uint8).tobytes()).decode()


def sharpness(img):
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def fc_regions(o):
    from scipy import ndimage
    lab, nreg = ndimage.label(o["forecast_warning"])
    out = []
    for i in range(1, nreg + 1):
        m = lab == i
        ys, xs = np.nonzero(m)
        out.append(dict(row=float(ys.mean()), col=float(xs.mean()), size=int(m.sum()),
                        eta=int(np.nanmin(o["eta_frames"][m]))))
    return out


def main():
    frames = np.load(ROOT / "data" / "demo_seq.npz")["frames"]
    p = demo_params()
    live = LiveDIC(frames[0], pixel_size_um=0.5, cfg=load_cfg())
    g = live.grid
    full = FullDIC(frames[0], g, warm=True)
    X, Y = g.X.astype(float), g.Y.astype(float)
    # virtual extensometer: two nodes on the mid row, 312 px apart
    r0 = g.shape[0] // 2
    ca, cb = 9, g.shape[1] - 10
    L0 = (g.xs[cb] - g.xs[ca])
    sharp0 = sharpness(frames[0])
    out = dict(n=len(frames) - 1, grid=list(g.shape), step=g.step, x0=int(g.xs[0]), y0=int(g.ys[0]),
               H=p.H, W=p.W, emax=EMAX, ext=dict(row=r0, ca=ca, cb=cb, L0_px=float(L0)), pixel_um=0.5,
               frames=[], img=[])
    drift = np.zeros(2)
    for n in range(0, len(frames)):
        small = cv2.resize(frames[n], (256, 256), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
        out["img"].append(base64.b64encode(buf.tobytes()).decode())
        if n == 0:
            continue
        o = live(frames[n])
        f = full(frames[n])
        u, v = displacement(X, Y, n, p)
        ext, eyt, exyt = gt_strain(X, Y, n, p)
        eeq_t = equivalent_strain(ext, eyt, exyt)
        _, _, _, eeq_f = strain_from_grid(f["U"], f["V"], g.step)
        e_gp = np.hypot(o["u_px"] - u, o["v_px"] - v)
        e_full = np.hypot(f["U"] - u, f["V"] - v)
        drift += global_shift(frames[n - 1], frames[n])
        ext_gp = ((g.xs[cb] + o["u_px"][r0, cb]) - (g.xs[ca] + o["u_px"][r0, ca])) / L0 - 1
        ext_true = ((g.xs[cb] + u[r0, cb]) - (g.xs[ca] + u[r0, ca])) / L0 - 1
        rec = dict(
            k=n, load=round(load_of(n, p), 4),
            eeq=q(o["eeq"], 0, EMAX), eeq_full=q(eeq_f, 0, EMAX), eeq_true=q(eeq_t, 0, EMAX),
            conf=q(o["confidence"], 0, 1), stage=b64(live.last_stages), crack=b64(o["crack"]),  # stage: 1 = stage 1, 2-3 = GP stages, 9 = fallback
            warn=b64(o["warning"]),
            regions=[dict(row=r["row"], col=r["col"], size=r["size"], excess=round(r["peak_excess"], 4))
                     for r in o["warning_regions"]],
            fc_regions=fc_regions(o),
            ms=round(o["runtime_ms"], 1), ms_full=round(f["ms"], 1), subsets=int(o["n_subsets"]),
            nodes=int(g.n), rmse=round(float(np.sqrt(np.mean(e_gp[np.isfinite(e_gp)] ** 2))), 4),
            rmse_full=round(float(np.sqrt(np.mean(e_full ** 2))), 4),
            ext=round(float(ext_gp), 5), ext_true=round(float(ext_true), 5),
            drift=[round(float(drift[0]), 3), round(float(drift[1]), 3)],
            sharp=round(sharpness(frames[n]) / sharp0, 3),
            lowconf=round(float(np.mean(np.nan_to_num(o["confidence"]) < 0.5)), 4))
        out["frames"].append(rec)
        print(f"frame {n} ms {rec['ms']} full {rec['ms_full']} subsets {rec['subsets']} rmse {rec['rmse']} "
              f"full {rec['rmse_full']} regions {len(rec['regions'])}", flush=True)
    out["note"] = ("All numbers on this page are MEASURED on the synthetic demo sequence (seed 200, 512 x 512 px, "
                   "8 px node grid) with a 4-core CPU in Python; runtimes include everything per frame. "
                   "Pixel size 0.5 um/px is an assumed value for display.")
    (ROOT / "demo").mkdir(exist_ok=True)
    (ROOT / "demo" / "data.json").write_text(json.dumps(out, separators=(",", ":")))
    print("wrote demo/data.json")


if __name__ == "__main__":
    main()
