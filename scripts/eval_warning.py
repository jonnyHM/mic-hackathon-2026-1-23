"""Early-warning evaluation on test cases with known weak spots / crack precursors.
python scripts/eval_warning.py [--cases T13_precursor_crack,T14_weak_spots,T04_combined,T01_uniform]
For each case: frames at which each true feature (crack precursor, weak spot, band) is first inside an alarm
region (within 40 px), the crack onset frame (first frame with an open crack), the lead time
(onset - first alarm near the crack), and false-alarm frames/regions (alarm regions > 40 px from every true
feature). Also reports the 'truth' frame at which each feature's true extra strain first exceeds the alarm's
min_excess (0.4 %). Writes results/warning_eval.csv."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dic.api import LiveDIC  # noqa: E402
from dic.bench import load_cfg  # noqa: E402
from dic.synth import crack_state, load_of  # noqa: E402
from score_testset import load_case  # noqa: E402


def features(p):
    """List of (name, kind, x, y, t_start) for true features, in px."""
    out = []
    if p.CRACK_OPEN > 0:
        out.append(("crack", "crack", p.CRACK_X * p.W, 0.1 * p.H, p.CRACK_T0))
    for i, sp in enumerate(p.weak_spots):
        out.append((f"weak{i}", "weak", sp[0] * p.W, sp[1] * p.H, sp[4]))
    return out


def near_band(p, x, y, d=40):
    if p.BAND_PEAK <= 0:
        return False
    th = np.deg2rad(p.BAND_ANGLE)
    return abs(np.cos(th) * (x - p.BAND_X * p.W) + np.sin(th) * (y - p.H / 2)) < d


def focus_cover(o, k=3, use_conf=True):
    """Node mask of the reduced-raster rectangles (as scan_focus.py focus_k_rects): warned, cracked or
    low-confidence (< 0.5) nodes, 2-node margin, one rectangle per region for the k largest, one box for the rest."""
    from scipy import ndimage
    foc = o["warning"] | o["crack"]
    if use_conf:
        foc = foc | (np.nan_to_num(o["confidence"], nan=1.0) < 0.5)
    if not foc.any():
        return foc
    foc = ndimage.binary_dilation(foc, iterations=2)
    lab, _ = ndimage.label(ndimage.binary_dilation(foc, iterations=1))
    sl = ndimage.find_objects(lab)
    sizes = sorted(((lab == i + 1).sum(), i) for i, s in enumerate(sl))[::-1]
    cover = np.zeros(foc.shape, bool)
    for _, i in sizes[:k]:
        cover[sl[i]] = True
    rest = foc & ~cover
    if rest.any():
        ys, xs = np.nonzero(rest)
        cover[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return cover


def crack_extent(crack):
    """Length of the flagged crack in nodes along its main axis (0 if none)."""
    if not crack.any():
        return 0
    ys, xs = np.nonzero(crack)
    return int(max(np.ptp(ys), np.ptp(xs)))


def grow_along_crack(cover, crack, growth):
    """Extend the focus box past the flagged crack by its last growth (nodes) + 2 along the crack's main axis,
    so that the tip stays inside while the crack grows (default since 2026-12-16, results/crack_box_coverage*.csv)."""
    if not crack.any():
        return cover
    ys, xs = np.nonzero(crack)
    ext = int(growth) + 2
    out = cover.copy()
    if np.ptp(ys) >= np.ptp(xs):
        out[max(ys.min() - ext, 0):min(ys.max() + ext + 1, cover.shape[0]), max(xs.min() - 2, 0):xs.max() + 3] = True
    else:
        out[max(ys.min() - 2, 0):ys.max() + 3, max(xs.min() - ext, 0):min(xs.max() + ext + 1, cover.shape[1])] = True
    return out


def acquire(frame, p, grid, cover, mode, rng, n_low=5, n_full=40):
    """Simulated acquisition: the test frame has the full-averaging noise p.noise (40x). 'fast' adds noise so that
    the whole frame has the n_low-average level (sigma * sqrt(40/5), ASSUMED independent per pass); 'focus' does that
    only outside the rectangles chosen from the previous frame (cover, node mask)."""
    if mode == "full":
        return frame
    extra = p.noise * 255 * np.sqrt(n_full / n_low - 1)
    add = rng.normal(0, extra, frame.shape)
    if mode.startswith("focus") and cover is not None and cover.any():
        H, W = frame.shape
        r = np.clip(np.round((np.arange(H) - grid.ys[0]) / grid.step).astype(int), 0, len(grid.ys) - 1)
        c = np.clip(np.round((np.arange(W) - grid.xs[0]) / grid.step).astype(int), 0, len(grid.xs) - 1)
        add[cover[r][:, c]] = 0
    return np.clip(np.round(frame.astype(float) + add), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cusum", action="store_true")
    ap.add_argument("--no-watch", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--testset", default=str(ROOT / "data" / "testset"))
    ap.add_argument("--acq", choices=["full", "fast", "focus", "focus_strict"], default="full",
                    help="simulated SEM acquisition: full 40x everywhere, fast 5x everywhere, or 5x + 40x rectangles")
    ap.add_argument("--no-grow", action="store_true", help="do not extend the focus box along a flagged crack")
    ap.add_argument("--full-every", type=int, default=0, help="with --acq focus*: every k-th image is a full 40x frame")
    ap.add_argument("--cases", default="T13_precursor_crack,T14_weak_spots,T04_combined,T01_uniform")
    a = ap.parse_args()
    rows = []
    for case in a.cases.split(","):
        frames, p = load_case(a.testset, case)
        live = LiveDIC(frames[0], cfg=load_cfg())
        live.warn.cusum = not a.no_cusum
        live.watch_suspects = not a.no_watch
        feats = features(p)
        first_alarm = {f[0]: None for f in feats}
        band_alarm = None
        fa_frames, fa_regions = 0, 0
        onset = next((n for n in range(p.n_frames) if crack_state(load_of(n, p), p)[1] > 0), None)
        crack_flag = None
        f_first = {f[0]: None for f in feats}
        f_fa_frames = 0
        rng = np.random.default_rng(12345)
        cover, area, prev_ext = None, [], 0
        for n in range(1, len(frames)):
            full_now = a.full_every > 0 and n % a.full_every == 0
            o = live(acquire(frames[n], p, live.grid, cover, "full" if full_now else a.acq, rng))
            cover = focus_cover(o, use_conf=a.acq != "focus_strict")
            ext = crack_extent(o["crack"])
            if not a.no_grow:
                cover = grow_along_crack(cover, o["crack"], max(ext - prev_ext, 0))
            prev_ext = ext
            area.append(1.0 if full_now else float(cover.mean()) if a.acq.startswith("focus") else (1.0 if a.acq == "full" else 0.0))
            if crack_flag is None and o["crack"].any():
                crack_flag = n
            fa_here = 0
            for r in o["warning_regions"]:
                x = live.grid.xs[0] + r["col"] * live.grid.step
                y = live.grid.ys[0] + r["row"] * live.grid.step
                hit = False
                for name, kind, fx, fy, _ in feats:
                    if np.hypot(x - fx, y - fy) < 40 or (kind == "crack" and abs(x - fx) < 40 and y < p.H * 0.5):
                        hit = True
                        if first_alarm[name] is None:
                            first_alarm[name] = n
                if near_band(p, x, y):
                    hit = True
                    band_alarm = band_alarm or n
                if not hit:
                    fa_here += 1
            fa_regions += fa_here
            # forecast warnings: nodes whose forecast reaches 2 % excess within 5 frames
            ys, xs = np.nonzero(o["forecast_warning"])
            fx_all = live.grid.xs[xs]; fy_all = live.grid.ys[ys]
            f_hit_any = np.zeros(len(xs), bool)
            for name, kind, fx, fy, _ in feats:
                h = (np.hypot(fx_all - fx, fy_all - fy) < 40) | ((kind == "crack") & (np.abs(fx_all - fx) < 40) & (fy_all < p.H * 0.5))
                f_hit_any |= h
                if h.any() and f_first[name] is None:
                    f_first[name] = n
            for i in range(len(xs)):
                if near_band(p, fx_all[i], fy_all[i]):
                    f_hit_any[i] = True
            f_fa_frames += int((~f_hit_any).any())
            fa_frames += fa_here > 0
        row = dict(case=case, n_frames=len(frames) - 1, crack_onset=onset, crack_flag_frame=crack_flag,
                   band_first_alarm=band_alarm, acq=a.acq, area40_mean=round(float(np.mean(area)), 3), false_alarm_frames=fa_frames, false_alarm_regions=fa_regions)
        row["forecast_false_alarm_frames"] = f_fa_frames
        for name, kind, fx, fy, ts in feats:
            row[f"{name}_first_forecast"] = f_first[name]
            row[f"{name}_first_alarm"] = first_alarm[name]
            row[f"{name}_t_start_frame"] = int(np.ceil(ts * (p.n_frames - 1)))
        if onset is not None and first_alarm.get("crack") is not None:
            row["crack_lead_frames"] = onset - first_alarm["crack"]
        if onset is not None and f_first.get("crack") is not None:
            row["crack_forecast_lead_frames"] = onset - f_first["crack"]
        rows.append(row)
        print(row, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "case", k))
    with open(ROOT / "results" / f"warning_eval{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
