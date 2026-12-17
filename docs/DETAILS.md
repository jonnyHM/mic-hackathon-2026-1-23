# Full details: AIDIC (Adaptive Inference DIC), live digital image correlation with uncertainty (challenge 1.23)

This is the complete lab notebook behind the short [README](../README.md): every result, every idea tried and rejected, and how to reproduce each number. Paths are relative to the repository root.

Challenge 1.23 (Saarland group): "AI-based displacement and strain measurement as a fast alternative to DIC".

**Answer in two sentences.** One per-pixel uncertainty map decides where to correlate (compute less), where the SEM should re-scan (scan less) and where to warn (crack and weak-spot early warning with a forecast). Frozen final results (section 2d): on 15 held-out synthetic cases ours has lower displacement error than classical DIC in 12 (11 of 14 over 3 seeds) at 1.5-3.7x less runtime, the precursor crack is warned 6 images before it opens, and focused SEM rescanning would save ~56 % of the 30.4 min frame (simulation; section 2e for the shot-noise limit).

**Prior art and what is new (our reading, based on abstracts).** Network first guess + IC-GN refinement exists (Niu et al., IMN-DIC, Exp. Mech. 65, 2025; RAFT-DIC, Exp. Mech. 2024, doi 10.1007/s11340-024-01040-6), and current DL-DIC tools report no calibrated uncertainty (RAFTcorr, 2026). Two-pass SEM imaging with selective rescanning exists for static samples (Dahmen et al., Sci. Rep. 6, 25350, 2016; SPARSE, arXiv 2604.24769); real-time damage maps from DIC strain changes exist (Christian et al., R. Soc. Open Sci. 2020). Not found: one calibrated uncertainty map, carried from image to image of a live in-situ SEM test, that decides where to correlate, sends low-confidence regions to classical DIC, warns before a crack opens, and selects the regions the SEM should rescan. Pixel-wise fusion of deep-learning DIC and subset DIC also exists: Liu, Zhao and Pan (Acta Mech. Sin. 43, 760833, 2027, doi 10.1007/s10409-026-60833-x; full text read) run both G-RAFT and Smart-DIC on the whole image pair and keep, per pixel, the one with the lower squared intensity residual. Their fusion costs more than either method (6.29 s vs 3.18 s and 2.24 s), works on single camera image pairs, and gives no calibrated confidence, no carry-over between images, no scan control and no warning. So "combine a network with subset DIC by a local quality measure" is not new; what we claim is the use of one calibrated uncertainty map to skip computation, steer the SEM scan and warn across a live sequence.

Live demo: run `python -m http.server` in the repository folder and open http://localhost:8000/demo/ (synthetic sequence, every number on it from our runs); notebook version: `notebooks/demo.ipynb`.
Side-by-side demo, classical DIC vs ours on six scenarios: open http://localhost:8000/demo_compare/ the same way (data from `scripts/make_compare_data.py`).
Notebook demo (runs on a central processor (CPU), synthetic data): `notebooks/demo.ipynb`.
Processing scheme: `figures/processing_scheme.png` / `.svg` (`scripts/make_scheme.py`).

## Quickstart (Windows, CPU laptop)

Needs Python 3.12 or 3.13 from python.org (the pinned numpy 2.5.5 has no build for 3.10 or 3.11) (tick "Add python.exe to PATH") and git. In PowerShell:

```powershell
git clone https://github.com/jonnyHM/mic-hackathon-2026-1-23.git
cd mic-hackathon-2026-1-23
py -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -e .
aidic demo --out results_demo          # 4 synthetic frames, about 15 s
start results_demo\index.html
```

Your own images (TIF, PNG, BMP, JPG; same size as the reference):

```powershell
aidic run --ref C:\SEM\ref.tif --cur C:\SEM\load1.tif C:\SEM\load2.tif --pixel-size 0.03722 --crop-bottom 244 --out C:\SEM\results
aidic watch --ref C:\SEM\ref.tif --dir C:\SEM --pixel-size 0.03722 --crop-bottom 244 --out C:\SEM\results
```

- `watch` processes every new image saved into the folder (Ctrl+C stops); `watch.bat` and `run_demo.bat` are double-click versions.
- `--crop-bottom 244` removes the Zeiss info bar of the 3072 x 2304 example images; `--smooth 1` for noisy images (the 2500x example: correlation 0.63 -> 0.91); `--mode incremental` for strains above ~5 %; `--roi mask.png` to limit the area.
- Output per image: `frame_###.npz` (u, v in px and um, exx, eyy, exy, e1, e2, equivalent strain, confidence, crack flags, warning maps), `frame_###.png`, `summary.csv` (runtime, mean strains, virtual extensometer, warnings, ETA), `index.html`.
- Measured on the 1000x example (Linux cloud CPU, 4 cores): about 30 s for the first image after the reference (all 23,188 subsets); later images use fewer subsets.
- Optional network path: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- Smoke test: `pip install -e .[test]` then `pytest`.
- Known gap: on the real SEM images the confidence map is near 0 everywhere, because the zero-normalised cross-correlation (ZNCC)-to-sigma table was calibrated on synthetic speckle (ZNCC > 0.985) and the real images reach 0.94-0.97. Treat confidence on real images as relative, not absolute.

## 1. Method (task PDF Figure 1 path)

1. **Network** (`dic/learn.py`, 266,260 parameters): input = reference, current warped by DIS optical flow, difference, |difference|, DIS flow. Output = residual flow + log-variance per pixel (Gaussian NLL, conformal sigma scale). Trained on CPU (28 min) on synthetic speckle and on crops of the two real reference images (never the current images).
2. **Adaptive GP-DIC** (`dic/adaptive.py`): batched IC-GN (ZNCC, first-order shape, bicubic B-spline) only on chosen nodes:
   - coarse lattice (every 4th node);
   - nodes whose last increment departs from the local 5x5 mean by > 0.02 px ("where it moved");
   - nodes with the largest GP variance (GP = affine trend + short + long SE kernel, carried across frames);
   - small subsets (17 px) where the strain gradient is high;
   - classical full DIC fallback (warm, then cold search) around low-ZNCC nodes; measured values are kept only where ZNCC passes the adaptive threshold.
3. **Confidence** 0-1 = P(|error| < 0.05 px) from the calibrated sigma (split-conformal on calibration seed 1).
4. **Early warning** (`dic/warning.py`): z = (local equivalent strain - specimen median) / propagated strain sigma; alarm if z > 4, excess > 0.4 %, 2 frames in a row. Forecast: quadratic over the last 6 frames, ETA to 2 % excess, horizon 5 frames.
5. **Task API** (`dic/api.py: LiveDIC`): inputs reference, current, ROI, pixel size, previous result, mode `reference` or `incremental`; outputs u, v (px and um), exx, eyy, exy, e1, e2, equivalent strain, confidence, crack flag, warning z / regions / forecast / ETA, runtime ms, subsets used.

## 2. Held-out robustness (14 cases x 30 frames, seeds 100-113, never tuned on)

Full tables (smooth, band, crack, strain, runtime, subsets, coverage): `results/robustness_table.md`. Displacement RMSE in px over all nodes outside the crack zone, runtime per frame in ms:

| case | Full DIC 31 px | Full DIC 17 px | GP-DIC | GP-DIC + DIS | AI net | DIS | Farneback | OpenPIV |
|---|---|---|---|---|---|---|---|---|
| T01 uniform | 0.009 | 0.020 | 0.009 | 0.009 | 0.033 | 0.035 | 0.017 | 0.107 |
| T02 band | 0.048 | 0.031 | 0.037 | 0.035 | 0.039 | 0.047 | 0.041 | 0.148 |
| T03 crack | 0.009 | 0.020 | 0.011 | 0.009 | 0.035 | 0.035 | 0.017 | 0.104 |
| T04 combined | 0.050 | 0.038 | 0.038 | 0.036 | 0.040 | 0.051 | 0.042 | 0.167 |
| T05 noise 3 % | 0.060 | 0.073 | 0.049 | 0.049 | 0.055 | 0.059 | 0.057 | 0.157 |
| T06 blur | 0.051 | 0.061 | 0.043 | 0.042 | 0.046 | 0.055 | 0.044 | 0.164 |
| T07 brightness | 0.049 | 0.041 | 0.045 | 0.043 | 0.042 | 0.076 | 0.053 | 0.162 |
| T08 SEM scan distortion | 0.306 | 0.302 | 0.300 | 0.300 | 0.301 | 0.300 | 0.304 | 0.343 |
| T09 pattern loss | 0.066 | 1.141 | 0.050 | 0.050 | 0.050 | 0.056 | 0.048 | 0.300 |
| T10 large deformation 15 % | 24.9 | 20.5 | 0.615 | 0.510 | 0.368 | 0.217 | 0.273 | 6.37 |
| T11 fine speckle | 0.045 | 0.022 | 0.030 | 0.027 | 0.030 | 0.066 | 0.037 | 0.103 |
| T12 coarse speckle | 0.052 | 7.10 | 0.048 | 0.048 | 0.048 | 0.057 | 0.052 | 0.316 |
| T13 precursor crack | 0.010 | 0.021 | 0.011 | 0.010 | 0.034 | 0.035 | 0.017 | 0.103 |
| T14 weak spots | 0.009 | 0.019 | 0.010 | 0.010 | 0.035 | 0.034 | 0.017 | 0.100 |
| runtime, T04 (ms) | 1465 | 622 | 665 | 985 | 385 | 18 | 78 | 59 |

What the table says:
- **Smooth regions:** GP-DIC is within 0.006 px of full DIC 31 px (e.g. 0.009 vs 0.009 px on T01, 0.012 vs 0.006 on T11) with 20-39 % of subsets and 1.7-2.8x lower runtime in the 11 cases other than T05, T08, T10 (T01: 484 vs 1372 ms). computed from `results/robustness_table.md`.
- **Shear band:** the network is best or near best (T04: 0.063 px vs 0.140 full DIC 31 px, 0.064 full DIC 17 px).
- **Crack zone:** the network is best in every crack case (0.12-0.22 px vs 0.28-0.37 for DIC and GP-DIC, excluding T08).
- **Large deformation (T10):** reference-mode DIC fails (25 px). GP-DIC's fallback keeps it at 0.5-0.6 px. `LiveDIC` in incremental mode (re-reference every 5 frames) gives 0.175 px, the best of all methods; on T04 incremental mode costs accuracy (0.057 vs 0.038 px), so it should be switched on only at large strain (our view).
- **Failures (before the fixes in section 2b):**
  - T08 SEM scan distortion: every method ~0.30 px, and the confidence map misses it (90 % interval coverage 0.12-0.14). Row-wise distortion needs its own correction; not done.
  - T05 3 % noise: GP-DIC falls back on 87 % of subsets, so no speed gain, and coverage is 0.75 (under-confident sigma).
  - 17 px full DIC breaks on coarse speckle (T12, 7 px) and pattern loss (T09, 1.1 px).
- OpenPIV (translation-only windows) is ~10x worse than DIC everywhere; rejected as a method, kept as a baseline.

## 2b. Fixes for the three failures (all 14 cases rescored; `results/fixes_before_after.md`)

| failure | fix | before | after |
|---|---|---|---|
| T08 SEM scan distortion | Row-wise correction (`dic/fields.py: scan_row_offsets`): a drift during the raster shifts whole rows, so d(y) is the median over x of the difference between adjacent node rows, summed; its constant and linear parts are kept as real rigid motion. Sigma is widened by half the size of d. | GP-DIC 0.300 px, coverage 0.12 | 0.089 px, coverage 0.99 |
| | same, other methods | AI net 0.301, full DIC 0.306, DIS 0.300 | 0.086, 0.097, 0.094 |
| T05 3 % noise | Noise-adaptive re-measure threshold: max(0.02 px, 4 sigma of the increments), sigma from the median increment / 1.177 | GP-DIC 87 % subsets, 1747 ms, coverage 0.75 | 36 % subsets, 1081 ms, coverage 0.87; RMSE 0.049 -> 0.050 |
| T14 weak spots | cumulative-sum (CUSUM) (Page 1954) on the excess strain, k = max(0.1 %, 3 sigma), h = 0.5 %-frames (set a priori, not tuned) + measure next frame where the statistic builds up | first alarm at frames 28 / 25 / never (spots start 6 / 12 / 18) | 20 / 22 / never |

- Other cases are unchanged by the fixes (within 0.002 px; the AI net improves by 0.002-0.004 px in most cases).
- The remaining T08 error (~0.09 px) is mostly the mean of the distortion, which cannot be told apart from rigid motion of the specimen without a fixed marker. Strain was already unaffected by it (equivalent strain RMSE 0.005 before and after), because a row shift changes u only along y.
- Prior art: SEM line-shift and drift artifacts have been corrected inside an integrated DIC framework (Maraghechi et al., Exp Mech 2019, https://link.springer.com/article/10.1007/s11340-018-00469-w) and with time-spaced images (Sutton et al., Exp Mech 2007, https://doi.org/10.1007/s11340-007-9041-0; Mello et al., Exp Mech 57, 2017, https://link.springer.com/article/10.1007/s11340-017-0303-1). Ours is a cheap post-processing step on any field.
- Weak spots remain late: the measured excess at weak spot 0 is about 60 % of the true smoothed excess (subset and plane-fit smoothing of a 12 px spot), and the noise floor is about 0.07 % strain. Earlier detection needs smaller subsets at suspects (noisier) or a lower k (more false alarms); not tried, to avoid tuning on the test set.
- CUSUM side effect: false-alarm frames on T09 (pattern loss) go from 6 to 9; other cases unchanged (`results/warning_eval_nocusum.csv` vs `warning_eval_cusum.csv`).
- Not tried: denoising before matching (the noise fix removed the speed loss; accuracy was already equal to full DIC).

## 2c. Second round: speed, binning, large steps, SEM-like textures

**Comparison demo** (`demo_compare/data.json`, each method run alone on the CPU, classical = full DIC warm start, ours = `LiveDIC` with the DIS-flow prior, the CLI default):

| scenario | classical DIC error / time per frame | ours error / time per frame |
|---|---|---|
| smooth | 0.009 px / 1491 ms | 0.008 px / 494 ms (17 % subsets) |
| shear band | 0.048 / 1516 | 0.036 / 732 |
| crack | 0.010 / 1547 | 0.011 / 577; first warning image 15, crack opens image 18 |
| noise | 0.060 / 2364 | 0.050 / 1190 |
| scan distortion | 0.306 / 1783 (no scan correction); 0.097 / 1796 with the same row-wise correction as ours (`results/testset_summary_final_T08_sem_drift_scan.md`) | 0.088 / 963 (0.088 / 833 in that test-set run) |
| large load steps (7 frames, 5 % strain, 2 px drift) | 0.300 / 2379 | 0.041 / 1200 |

**Flow prior** (`gp_dic_flowprior_scan`, `flow_prior=True`): the DIS field, not the previous result, is the prior for unmeasured nodes. This removes the large-step failure: T10 0.221 px, T04 0.038, T01 0.008 px.

**Pixel binning** (`results/binning.csv`, `scripts/binning_test.py`): full DIC on 2x2-binned images, T04 459 ms / 0.0485 px vs 1762 ms / 0.0495 px at full resolution (timings taken under CPU contention); 4x4 binning 115 ms / 0.079 px. DIS gets worse with binning (0.05 -> 0.14 px).

**Mixed resolution** (`dic/fields.py:MixedResDIC`): 2x2-binned subsets where the field is smooth, full-resolution and 8 px half-width subsets where the strain gradient is high, full subsets at low-ZNCC (crack) nodes, DIS start each frame (`mixed_flow_scan`). Smooth 0.011-0.016 px, band 0.06-0.09 px (full DIC 0.14), ~380-620 ms per frame; T09 0.048 px, T10 0.79 px, crack zones 0.30-0.42 px. Summary: `results/testset_summary_mixedflow*.md`.

**SEM-like synthetic sequences** (`dic/realistic.py`, `scripts/make_realistic.py`): random-phase texture with the amplitude spectrum and grey-level histogram of each real reference, noise set to the measured real noise (7.3 / 18.9 / 11.5 grey levels), scan row shifts, 6 frames. Displacement RMSE:

| method | x2500-like (1536x2048) | 1000x-like (2060x3072) |
|---|---|---|
| DIS | 0.155 px | 0.121 px |
| GP-DIC, flow prior | 0.184 | 0.195 |
| mixed resolution + DIS start | 0.109 | 0.119 (88-96 % fine subsets, little saving) |
| full DIC (previous result as start) | 1.58 | failed |

The textures match spectrum and histogram but lack the sharp lamellae of the real images (judged by eye, `figures/realistic_vs_real.png`, not committed because it shows owner data).

**Hooke's law / equilibrium gap** (`dic/warning.py:equilibrium_gap`, `results/equilibrium_gap.csv`): residual of the Navier plane-stress equation on the measured field. T14 weak spots alarmed at frames 16/18 (CUSUM 20/22) but with 11 false-alarm frames; T01 0 false frames. Kept as an optional extra signal, not in the default warning.

## 2d. Tuning round and frozen final results (2026-12-15 PM)

One tuning round, done only on a separate tuning set (`data/tuneset`, `REP=9`, seeds 9100+i, never reported), then frozen:
- Warning thresholds (`scripts/tune_warning.py`, `results/warning_tuning.csv`): z_thr 4 -> 3.5, min_excess 0.004 -> 0.002, persist 2 -> 1. CUSUM k and h made no difference (k is set by 3 sigma).
- Measured-node uncertainty: a noise-propagation model (`meas_model="noise"`, sigma = kappa * sigma_n * sqrt(1/sum gx^2 + 1/sum gy^2) with sigma_n^2 = s^2 (1 - ZNCC) / ZNCC) replaces the ZNCC table; kappa = 4.06 from the calibration sequence (seed 1). On the real 2500x pair the 90 % bound holds for 87 % of nodes vs 21 % with the table (`results/real_confidence.json`; reference = full DIC).

Final held-out scores (`results/testset_summary_final_*`, `results/warning_eval_final.csv`), GP-DIC with DIS-flow prior and scan correction vs classical full DIC:
- lower displacement RMSE in 12 of 15 cases, at most 0.0016 px worse in T03/T13/T14; 1.5-3.7x less runtime; coverage of the 90 % bound 0.87-0.999.
- over 3 seeds (`results/replicates_ci.csv`): lower in 11 of the 14 replicated cases (10 of 13 without T10; T15 was run once); the losses are T03/T13/T14, by at most 0.0013 px.
- 3 seeds per case (`results/replicates_ci.md`, 13 cases without T10): 0.0348 +- 0.0017 px vs 0.0428 +- 0.0005 px, 629 vs 1603 ms per image (95 % CI), with the raw-flow start (section 2h; before it 0.0354 px, 605 ms). T10 (15 % strain), 3 seeds: 0.17 px vs 20.2 px.
- T15 "everything at once" (new case, scored once): ours 0.111 px / 731 ms, classical 0.121 px / 2186 ms, DIS 0.110, network 0.102 px (`results/testset_summary_T15.md`).
- Warnings: precursor crack 6 images before it opens (was 3); weak spots 15/19/30 for onsets 6/12/18 (was 20/22/missed); 0 false-alarm images on T01/T04/T13/T14; T09 (pattern loss) 9; T15 2.

New pieces:
- Crack-tip focus window (`dic/crackpath.py`, `scripts/eval_crackpath.py`): window along the growth direction (perpendicular to e1 at the tip, Erdogan & Sih 1963) contains the true tip 3 images later in 80-100 % of images on T03/T04/T08/T13, ~5 % of the frame. The speed extrapolation is not better than "tip stays".
- Focused SEM acquisition with reduced rasters (`scripts/scan_focus.py`, simulation): up to 3 rectangles at 40x around warned / cracked / low-confidence regions = 31 % of the frame on average, 13.3 instead of 30.4 min (56 %); scattered rows would give 73 %, one bounding box 32 %.

## 2e. Real SEM textures, retrained network, scan-time limit, cracks outside the boxes (2026-12-15 evening)

**Real-texture stress test** (`scripts/stress_real.py`, `results/stress_real_summary_base.csv`, `_semlike.csv`). A 560 px crop of a real SEM image is the material; it is deformed with the exact synthetic field (tension, band, crack) for 10 images. "mild" = 3 grey-level noise, 0.5 px/frame drift. "sem_problems" = 12 grey-level noise, 2 px/frame drift, row-wise scan distortion (0.4 px wave + 0.15 px jitter), 15 % contrast drift. Held-out = never seen in network training. Images are private/owner data: not in the repo, no figures written. Displacement RMSE (px):

| image (status) | condition | classical DIC | ours (GP-DIC) | network (old) | network (retrained) | DIS flow |
|---|---|---|---|---|---|---|
| own SEM image 3 (held-out) | mild | 0.137 | 0.135 | **0.108** | 0.119 | 0.132 |
| | sem_problems | 11.3 (lost) | 0.632 | **0.495** | 0.502 | 0.542 |
| very-border 10kx (held-out) | mild | 0.054 | 0.127 | **0.040** | 0.054 | 0.060 |
| | sem_problems | 2.89 (lost) | 0.199 | **0.144** | 0.150 | 0.172 |
| own SEM image 1 (seen) | mild | 0.140 | 0.127 | 0.124 | **0.121** | 0.128 |
| | sem_problems | 2.92 (lost) | 0.731 | 0.490 | 0.463 | 0.482 |
| Saarland 1000x ref (seen) | mild | 0.054 | 0.045 | **0.042** | 0.051 | 0.056 |
| | sem_problems | 1.54 (lost) | 0.160 | 0.166 | 0.160 | 0.170 |

- On real textures with 2 px/frame drift and scan distortion, classical warm-started DIC loses track in all 4 images (1.5-11 px); every flow-initialised method stays at 0.14-0.73 px.
- Real textures are much harder than speckle: 0.04-0.14 px in the mild condition vs ~0.01 px on speckle.
- Failure: on the very-border 10kx texture (mild) GP-DIC is 0.127 px vs 0.054 px for classical DIC. The method is frozen, so this is reported, not tuned.
- The old network is the best single method on both held-out images.

**Retrained network** (`--textures both --crack-gap --sem-aug --extra-tex`, our own SEM images minus image 3 and very-border; `models/aidic_semlike.pt`, not the default). Only 5 epochs in 30 CPU-min, because other jobs ran at the same time. Validation root-mean-square (RMS) 0.276 px vs 0.317 px for DIS on its own (harder) validation set. On the held-out speckle set it is worse than the old network in 15 of 15 cases (mean 0.055 vs 0.047 px without T10; `results/testset_summary_netcmp.csv`). On held-out real textures it is not better (table above). On the SEM-like 2500x sequence it is much worse: 0.713 vs 0.150 px (`scripts/score_realistic.py`; the 1000x-like sequence was not scored, time limit). It is better only on images it saw in training. **Decision: the old network stays the default.** A longer graphics processor (GPU) run (Colab) may change this (our view).

**How far can the SEM frame time go?** (`scripts/scan_limit.py`, `results/scan_limit.json`.) Set-up: real 1000x texture, known warp, noise for N line averages = sigma_40 x sqrt(40/N). Assumed: independent noise per pass, and frame time proportional to N. One pass = 0.76 min (computed from 30.4 min / 40).

| line averages N (frame min) | 40 (30.4) | 10 (7.6) | 5 (3.8) | 3 (2.28) | 2 (1.52) | 1 (0.76) |
|---|---|---|---|---|---|---|
| DIC error, 31 px subsets | 0.004 | 0.031 | 0.048 | 0.064 | 0.079 | 0.126 |
| per-subset noise bound, 31 px | 0.031 | 0.049 | 0.066 | 0.083 | 0.101 | 0.140 |
| DIC error, 51 px subsets | 0.007 | 0.019 | 0.028 | 0.037 | **0.045** | 0.066 |
| DIC error, pre-smoothed (sigma 1 px) | 0.003 | 0.045 | 0.069 | 0.092 | 0.114 | 0.163 |

- The error follows the shot-noise scaling: 0.126 px at N = 1 vs 0.048 px at N = 5, a ratio of 2.6 (sqrt(5) = 2.2).
- It sits at or below the per-subset noise bound, var(u) >= (sigma_ref^2 + sigma_N^2) / sum(gx^2) (Wang, Sutton et al., Exp. Mech. 2009). The measured error is lower than the bound here because the simulated reference noise is not independent and bicubic interpolation smooths noise. So the correlation itself has no headroom left at a given dose.
- What gains time:
  - more pixels per point: 51 px subsets meet 0.05 px at N = 2 (1.52 min instead of 3.8 min), at the cost of a coarser strain resolution of 1.90 um instead of 1.15 um (37.22 nm/px);
  - pooling across points and frames, which is what the GP prior and the network do.
- Pre-smoothing makes it worse.
- Floor at this beam setting: one pass, 0.76 min, giving 0.066 px with 51 px subsets. Below one pass the dose per pixel drops. Getting the same dose faster needs more beam current, which costs probe size (not quantified).
- Best combination (computed; the flagged area is an estimate): N = 2 fast frame with 51 px subsets (1.52 min), plus the focus rectangles at 10x (0.031 px) instead of 40x over 31 % of the frame (2.4 min) = 3.9 min instead of 30.4 min (87 % saving). If the flagged area is twice as large, this becomes 6.3 min (79 %).

**Crack or weak spot appearing outside the high-quality boxes** (`scripts/eval_warning.py --acq`, frozen test set, `results/warning_eval_acq_*.csv`). The noise in each image is set by the rectangles chosen from the previous image: 40x inside, 5x (assumed sqrt(8) more noise) outside. Alarm image numbers:

| acquisition | area at 40x | T13 crack (opens at 19) | T14 weak spots (start 6 / 12 / 18) | T15 all at once (crack 19, weak spot 12) | T01 false alarms |
|---|---|---|---|---|---|
| 40x everywhere (reference) | 100 % | 13 | 15 / 19 / 30 | crack 17, weak 25 | 0 |
| 5x everywhere | 0 % | 15 | 20 / 24 / missed | crack 19, weak missed | 0 |
| boxes: warned + crack + confidence < 0.5 | 52-57 % (T01: 50 %) | 14 | 14 / 18 / 30 | crack 19, weak missed (box area ~100 %) | 0 |
| boxes: warned + crack only | 2-3 % (T15: 22 %) | 15 | 20 / 24 / missed | crack 19, weak missed | 0 |

- A feature that starts outside the boxes is still found, but at the 5x speed: about 5 images later for weak spots, 2 images later for the crack. The latest and weakest spot is missed.
- With the confidence rule, half of the frame is rescanned on these synthetic cases, which is much more than the 31 % measured on the demo sequence. The warnings then match full 40x, but the time saving drops to 33 % (30.4 x (5/40 + 0.55) = 20.5 min).
- The trade-off is time vs warning delay. A cheap fix (not tested): rescan a few random tiles at 40x in every image, so that every region gets a high-quality look every k images.
- T15 is one noise realisation. Its focus run differs from the 40x run although the box covers almost everything, because image 1 is always taken at 5x. Treat T15 rows as noisy.

**Fix tested: one full 40x frame every 5th image** (`eval_warning.py --acq focus_strict --full-every 5`, frozen, scored once; `results/warning_eval_acq_strict_full5*.csv`). Boxes come from warned and cracked nodes only. Alarm image numbers, with the 40x-everywhere reference in brackets:
- T14 weak spots: 15 / 20 / 30 (15 / 19 / 30). T13 crack: 14 (13). T15: crack 17, weak spot 25 (17, 25). T04 crack: 15 (19), band 14 (14). False alarms: 0, except T15 with 2, the same as the reference.
- Area at 40x, averaged over images (full frames counted as 1): 22 % (T13, T14), 36 % (T15), 46 % (T04). Mean frame time = 30.4 x (0.8 x 5/40 + area) = 9.8 / 9.9 / 14.1 / 17.1 min, a 68 / 67 / 54 / 44 % saving (assuming time proportional to area x averages).
- So the periodic full frame removes most of the delay for damage that starts outside the boxes: at most 1 image late, vs about 5 without it. T04 alarming earlier than the reference is one noise realisation, not a real gain.

**Longer training attempt failed.** Two machine restarts stopped the long run. The resumed run (the cosine learning rate jumps back up on resume) collapsed to the DIS prior: validation 0.318 px = DIS 0.317 px at epochs 6-7. It was stopped and not scored. The 30-min `_semlike` model and the original model are unchanged; the original stays the default.

**GitHub demo**: `notebooks/demo.ipynb` (synthetic data only, executed, outputs visible on GitHub; rebuild with `python scripts/make_demo_notebook.py`).

## 2f. Open real data and the GPU-trained network (2026-12-16)

**Smith et al. 2026** (Ultramicroscopy 280, 114244; data Zenodo 10.5281/zenodo.16633511, CC BY 4.0), case study 1: Ti alloy, nano-speckle HRDIC, BSE, 2048 x 2048 px, 12 load steps. No ground truth: classical full DIC (cold start, same subset) is the reference. Held-out fields 5_5, 2_6, 9_5 (`scripts/run_smith2026.py`, `results/smith2026*.csv`); six other fields (step 0) are offered as training textures. Medians over steps, ours = LiveDIC without scan correction:

| Field | Steps | Full DIC | Ours | Median node difference | Worst mean exx difference |
|---|---|---|---|---|---|
| 5_5 | 11 | 11.7 s | 6.8 s | 0.021 px | 0.001 pp |
| 2_6 | 11 | 14.0 s | 6.4 s | 0.026 px | 0.003 pp |
| 9_5 | 9 | 11.6 s | 7.0 s | 0.020 px | 0.24 pp |

With scan correction on (CLI default) the difference grows by about 0.15 px; on step 19 of field 5_5 this is exactly the removed row offsets. On field 9_5 full DIC's mean exx drops at the steps with 73-81 px shifts while ours rises steadily; which is right is not settled (the authors' DaVis export could decide). LiveDIC's confidence is low on this texture (median 0.14).

**GPU-trained network** (`notebooks/colab_train_aidic.ipynb`, 160 epochs in 100 min, best validation RMS 0.233 px vs 0.318 for DIS alone; weights in `models/aidic_gpu.pt`; the training images are not published). Held-out set (`results/testset_summary_netcmp_gpu_*.csv`), network alone with scan correction:

| | Original network | GPU network | Classical DIC | GP-DIC (headline) |
|---|---|---|---|---|
| Mean error, 14 cases without T10 | 0.047 px | 0.038 px | 0.048 px | 0.041 px |
| T10 (15 % strain) | 0.36 px | 4.28 px | 24.9 px | 0.22 px |
| T10 re-rendered (edge fix) | 0.37 px | 4.32 px | 26.7 px | 0.22 px |
| Cases better than original network | - | 14 of 15 | - | - |

Smith fields (`scripts/smith_netcmp.py`, `results/smith2026_netcmp_*.csv`): median node difference from full DIC 0.032-0.037 px (GPU) vs 0.048-0.056 px (original); share of nodes inside the 90 % bound 0.95-0.97 vs 0.82-0.88. The network was chosen after seeing held-out scores (two candidates), a small selection effect. The T10 failure comes from training strains of at most 3 %; `--large-strain` adds pairs with up to 15 % (retrain pending). Until then large strains stay on the GP-DIC path.

**Large-strain retrain** (`--large-strain 0.3`, tag `_gpu_ls`, 163 epochs in 100 min on Colab, best validation RMS 0.264 px vs 0.331 for DIS on the harder validation set; weights in `models/aidic_gpu_ls.pt`). Held-out (`results/testset_summary_netcmp_gpu_ai_dic_gpu_ls_scan.csv`): T10 0.206 px (best of all methods; GP-DIC 0.221, GPU network 4.28), but mean over the other 14 cases 0.045 px vs 0.038 px for the GPU network (better than it in 1 of 15 cases; worst on the brightness change T07, 0.069 vs 0.033 px). Smith fields (`results/smith2026_netcmp_ls_*.csv`): median node difference 0.032-0.040 px, 90 % bound holds for 0.96-0.97 of nodes, about the same as the GPU network. T10 is a held-out case and this retrain targets it, so its T10 score is partly tuned to the test. Decision (Jonathan, 2026-12-16): the GPU network is the network we report; large strains stay on the GP-DIC path (0.22 px on T10), which is also what the `aidic` CLI runs. The large-strain network is kept as a tested alternative.

**Does the focus box keep up with a growing crack?** (teammates' question; `scripts/crack_box_coverage.py`, `results/crack_box_coverage*.csv`, held-out crack cases, focus boxes chosen from the previous image.) The boxes are recomputed every image from the crack and warning flags, so they grow with the crack. In T03, T04 and T13 the whole crack and its tip are inside the box in every image once the crack is flagged. Misses: (1) the first 1-2 images after a crack appears without a precursor (T03, T04: tip outside in 2 of 12 images), because the box comes from the image before; (2) with all disturbances at once (T15) the crack is flagged late, and the tip is outside the box in 10 of 12 images (80 % of crack nodes inside on average). Fix tested (`--grow`): extend the box past the flagged crack by its last growth + 2 nodes along the crack. T15: tip inside in every image after the crack is flagged (5 misses fewer), box area 49 -> 52 %; no change on the other cases. Misses before the crack is flagged remain; the full frame every 5th image (above) bounds them to at most 4 images.

Visual check of the large-strain data (`scripts/check_large_strain.py`, `figures/check_large_strain.png`): a generated training pair has median exx 16 % and eyy -4 % (Poisson), as intended. T10 showed two generator artefacts at the image edges where the band meets the border: smeared speckle (the reference had only a 12 px margin, T10 moves up to 43 px) and dark wedges (pixels where the warp did not invert were drawn as a crack gap although T10 has no crack). Fix in `dic/synth.py`: margin = largest displacement + 12 px when it exceeds 12 px, and gap pixels only while a crack is open. The other 14 cases regenerate byte-identical; T10 was re-rendered (new speckle, same ground truth) and rescored (`results/testset_summary_t10fix_*.csv`): GP-DIC 0.225 px (was 0.221), large-strain network 0.211 (0.206), original network 0.366 (0.364), GPU network 4.32 (4.28), classical DIC 26.7 (24.9). The artefact did not drive the T10 result.

## 3. Early warning (`results/warning_eval.csv`)

| case | crack opens (frame) | alarm | forecast alarm | ZNCC crack flag | false-alarm frames |
|---|---|---|---|---|---|
| T13 precursor crack | 19 | 16 (3 frames early) | 15 (4 early) | 22 | 0 |
| T03 crack, no precursor | 19 | 23 | 19 | 22 | 0 |
| T04 combined | 19 | 23 | 19 | 21 | 1 (forecast) |
| T01 uniform / T02 band | - | - / band 16 | - | - | 0 |
| T14 weak spots (start 6, 12, 18) | - | 28, 25, never | - | - | 0 |

A crack with a growing process zone is warned before it opens; a crack without one is found when it opens. Weak spots with 1-3 % extra strain are found late or not at all: sensitivity is the weak point.

## 4. Real SEM pairs (`results/real_pairs.csv`; images not included, owner data)

No ground truth; full DIC is the reference.

| pair | method | time | agreement with full DIC (px RMSE, best 90 % ZNCC nodes) |
|---|---|---|---|
| 1000x TIF, 3072x2304 | full DIC, 21,960 nodes | 36.8 s | - |
| | DIS | 0.26 s | 0.074 |
| | GP-DIC + DIS, 25 % subsets | 10.2 s | 0.051 |
| 2500x BMP | full DIC | 61.5 s | ZNCC only 0.6-0.7 (surface changed) |
| | DIS | 0.12 s | 0.56 |
| | GP-DIC + DIS | 61.2 s (100 % fallback) | 0.38 |

Both pairs show stripes in the strain maps with every method; probably scan distortion during the 30.4 min frame (not verified).

**2500x pair diagnosis** (`results/x2500_diagnosis.json`, `results/real_registration.json`): the 2500x images are a zoom of the 1000x area near (930, 700) px of the 1000x frame (SIFT similarity, 0.60 1000x-px per 2500x-px). Within the pair: scale 1.0029, rotation 0.46 deg. The low ZNCC comes from pixel noise: 18.9 grey levels in the reference, 11.5 in the current image, 7.3 in the 1000x images; ZNCC is about equal in low- and high-strain regions. Gaussian pre-smoothing with sigma 1 / 2 / 3 px raises median ZNCC from 0.63 to 0.911 / 0.958 / 0.97 (`aidic run --smooth 1`).

**Scan correction on real pairs** (`results/real_pairs_scan.csv`): horizontal stripes are removed, vertical stripes remain; agreement with full DIC unchanged (1000x GP-DIC 0.051 -> 0.053 px).

**SEM scan modes in the metadata**: Reduced Raster (W 184, H 126, position), Spot and Line Scan modes (off), Ext.Scan Control False, dwell 100 ns, line averaging 40, line time 790.53 ms, scan rotation 77 deg. Re-scanning only flagged regions would use Reduced Raster; whether this instrument can be scripted (ZEISS remote API) is not verified.

## 5. Scan less (simulation, `results/scan_budget.json`)

The 1000x frame takes 30.4 min (metadata: 40x line averaging, 790.53 ms per line). DIC takes seconds, so the scan is the bottleneck. Policy: scan the frame at 5 line averages, re-scan the flagged fraction f at 40. On the demo sequence f = 0.151 on average, giving 8.4 min instead of 30.4 min, a 72 % saving.
- Assumptions: frame time proportional to line averages; noise proportional to 1/sqrt(averages) (DIC RMSE at 5 averages 0.047 px vs 0.004 px at 40 on real texture with simulated noise).
- If f is 2x larger (0.30): 13.0 min, 57 % saving. If the noise is 2x higher than assumed, 20 averages are needed for the same error: ~19.8 min, 35 % saving.

## 6. Everything tried and how it worked out

Sources: `results/robustness_table.md` (held-out cases), `results/bench_*.csv` (tuning sequence seed 0), files named per row.

| idea | accuracy | runtime | verdict |
|---|---|---|---|
| Adaptive GP-DIC (GP carried across frames, staged subsets) | within 0.006 px of full DIC in smooth regions, 20-39 % subsets | 1.7-2.8x faster than full DIC | **kept** |
| GP-DIC + DIS flow gating | slightly better than GP-DIC (T04 0.036 vs 0.038 px) | +30-50 % time | kept as option |
| Trained network (Figure 1 AI path) | best in band (T04 0.063 vs 0.140 px) and crack zones (0.12-0.22 vs 0.28-0.37 px); worse in smooth (0.033 vs 0.009 px) | ~250-400 ms | **kept** |
| Network + IC-GN refinement of uncertain nodes | band worse (IC-GN overwrites better network values) | - | rejected |
| Early warning (z-score + persistence) + forecast | precursor crack warned 3 (alarm) / 4 (forecast) frames before opening, 0 false-alarm frames on no-crack cases | negligible | **kept** |
| CUSUM + measure-where-suspicious | weak spots 28/25 -> 20/22 (start 6/12), third missed; T09 false-alarm frames 6 -> 9 | negligible | kept, still late |
| Row-wise SEM scan correction | T08 0.30 -> 0.09 px, coverage 0.12 -> 0.99 | <1 ms | **kept** |
| Noise-adaptive re-measure threshold | T05 subsets 87 -> 36 %, RMSE 0.049 -> 0.050 | 1747 -> 1081 ms | **kept** |
| Incremental mode (re-reference every 5 frames) | T10 (15 % strain) 0.175 px vs 25 px reference DIC; T04 worse 0.057 vs 0.038 | similar | kept for large strain |
| Scan-less policy (re-scan flagged rows at 40x) | ~72 % of the SEM frame time saved (simulation, section 5) | - | kept, simulation only |
| **OpenPIV** (translation-only windows 32 px, overlap 24) | 0.10-0.12 px smooth (DIC 0.009-0.012); 0.30 px pattern loss / coarse speckle; 6.4 px on T10 | 55-70 ms per frame | rejected: ~10x less accurate than DIC, no strain inside a window |
| **Canny edge crack detector** (new edges after warping) | T03: flag at frame 24 vs ZNCC flag 22 (crack opens 19); T04, T06, T13: never flagged; 0 false flags | 5-16 ms | rejected: later than ZNCC or never (`results/edge_crack.csv`) |
| **Fourier-Mellin / log-spectrum difference** (local log-polar FFT phase correlation for dilatation, 64 px windows, T02) | dilatation RMSE 0.0020-0.011 vs DIC 0.00018-0.0062, i.e. 1.8-11x worse | ~2.2 s per frame | rejected: worse and slower (`results/fourier_mellin.json`) |
| Speckle-dot (feature) tracking instead of rectangles | smooth 0.013 px, band 0.145 px (subsets 0.010 / 0.134) | 308 ms | rejected |
| CLAHE / unsharp contrast enhancement | DIC 0.0101 -> 0.011 px; DIS 0.038 -> 0.030 px | - | rejected for DIC |
| Uniform (non-adaptive) node placement | band 0.223 vs 0.101 px (tuning seq) | - | rejected |
| Constant-velocity prior | unstable, error grows over frames | - | rejected |
| Farneback / DIS optical flow alone | 0.017 / 0.035 px smooth | 78 / 18 ms | baselines; DIS used as initialiser |
| DIS-flow prior for GP-DIC (section 2c) | large steps 0.300 -> 0.041 px; T10 0.221 px | ~500-1200 ms | **kept, CLI default** |
| 2x2 pixel binning, whole image | T04 0.0485 vs 0.0495 px | ~4x faster | kept as option |
| Mixed resolution (binned where smooth) | band 0.06-0.09 vs 0.14 px (full DIC) | 380-620 ms | kept as option |
| Equilibrium gap (Hooke's law) as warning | weak spots 16/18 vs 20/22, but 11 false frames | - | optional |
| Fourier log-polar with low-frequency removal (band-pass) | ring band-pass -7 % to +1 %, still 1.7-3x worse than DIC | ~7 ms/node vs 0.43 | rejected (`results/fourier_bandpass.json`) |

## 7. Task compliance (task PDF sections 4-5)

| requirement | where |
|---|---|
| inputs: reference, current, ROI, pixel size, previous result | `LiveDIC(ref, roi_mask, pixel_size_um, previous=...)` |
| outputs u, v px and um; exx, eyy, exy; principal; equivalent | `LiveDIC.__call__` |
| 0-1 confidence; runtime ms | `confidence`, `runtime_ms` |
| reference and incremental mode | `mode=` |
| fallback to classical DIC in critical regions | adaptive fallback in `dic/adaptive.py` |
| noise, blur, drift, brightness, cracks | test cases T05-T09, T03/T13 (section 2) |
| stop before crack / ROI to zoom / early detection / live extensometer | warnings + forecast + demo page |

## 8. Reproduce

```
pip install -r requirements.txt            # Python 3.13
python scripts/make_testset.py data/testset  # or use the committed data/testset
python scripts/calibrate.py                  # seed 1 -> results/calibration.json
python scripts/train_aidic.py                # ~30 CPU-min; models/aidic.pt is committed
python scripts/score_testset.py --methods full_dic_warm,gp_dic,ai_dic,dis_flow --tag _x
python scripts/merge_tables.py               # -> results/robustness_table.md
python scripts/eval_warning.py
python scripts/make_demo_data.py && python scripts/scan_budget.py
python scripts/run_real_pairs.py             # needs the owner images in data/real/
```

Data: `data/testset/` (14 cases + ground truth, see its README), `data/seq_seed0.npz` (tuning), `data/seq_seed1.npz` (calibration), `data/demo_seq.npz`, `data/trainset_speckle_part1/2.npz` (synthetic training set; real-image crops are excluded).

## 9. Caveats
1. All accuracy numbers are on synthetic data; the real pairs have no ground truth.
2. Runtimes are Python on 4 CPU cores; compiled or GPU DIC changes absolute numbers.
3. The scan-less saving is a simulation (section 5).
4. Scan distortion is corrected only for row shifts (fast scan along x); other SEM distortions are not modelled.

## Acknowledgements

AI use: Claude (Anthropic) assisted with coding and refined the texts.

## 2g. Scan-order replay on the owners' 1000x pair (2026-12-16)

`scripts/scan_order_real.py N_LOW` re-acquires the real current image in a simulation, row by row: a fast pass with N_low line averages (noise from the measured 40x noise, scaled by sqrt(40/N)), the drift path measured on the 40x frame (0.76 px rms row shift) replayed in wall-clock time, rescan boxes chosen from our uncertainty map at 40 averages, and a linear drift of 0-0.1 px/min (an assumption) between the fast pass and each box. Full DIC on the composite image is compared with full DIC on the real 40x image (the reference; no ground truth on real data), after row-shift correction and removal of an affine term (uniform drift cannot be told apart from specimen motion). Results in `results/scan_order_real.csv`; images are never saved.

| Acquisition | Scan time | Saved | Error vs 40x DIC (RMS / 95th pct) |
|---|---|---|---|
| Full 40x frame | 30.4 min | 0 % | reference |
| Fast pass, 20 averages | 15.2 min | 50 % | 0.022 / 0.038 px |
| Fast pass, 10 averages | 7.6 min | 75 % | 0.034 / 0.060 px |
| Fast pass, 5 averages | 3.8 min | 88 % | 0.052 / 0.093 px |
| 5 averages + boxes (17 % of frame), stitched | 9.0 min | 70 % | 0.51-0.53 / 1.4 px |
| 5 averages + boxes, each box registered to the fast pass | 9.0 min | 70 % | 0.070-0.074 / 0.13 px |

- On this pair the saving comes from the fast pass: 10 averages give the same quality as the 40x frame (below the 0.05 px bar) in 25 % of the scan time, including the replayed scan distortion.
- Rescan boxes hurt here. A box acquired minutes after the fast pass is offset by the drift wander between the two times (about 1 px), which row correction cannot remove because a box spans only part of each row. One registration shift per box brings it to 0.07 px, still above the fast pass alone. The drift rate (0 to 0.1 px/min) changes the result little; the measured wander dominates.
- Our absolute confidence rule (confidence < 0.5) flags 67-77 % of nodes on this real image, so the box covers 89 % of the frame and nothing is saved; the relative rule (10 % least certain nodes) gives 17-19 %. Confidence on real SEM images is not yet calibrated (see Known gaps).
- Limits: one static image pair; the reference is the 40x DIC, not ground truth; noise is assumed independent per pass; the drift path is the measured one replayed, so a real fast frame may drift differently.

## 2h. Raw-flow start where the flow changes sharply (2026-12-16, kept)

Tried after the external-data test and the diagnosis video showed that the box-smoothed flow prior doubles the error in bands (T04: flow 0.102 px, prior 0.164 px). With `raw_start=True` (`dic/adaptive.py`), nodes whose flow is rough (local flow std > `rough_thr`) start IC-GN from the unsmoothed DIS flow at the node instead of the smoothed prior. Everything else is unchanged. Scored on all held-out cases, 3 seeds (`results/testset_summary*_rawstart.csv`, method `gp_dic_flowprior_raw_scan`):
- no case got worse by more than 0.0001 px; 19 of 43 case-seed runs improved by more than 0.001 px (bands -0.003 to -0.005 px);
- mean without T10: 0.0348 +- 0.0017 px (was 0.0354), 629 ms vs 627 ms for the old setting when both are recomputed from the same files (the table's older 605 ms row used a different file order; run times vary by about 5 %);
- T10 (15 % strain): 0.17 +- 0.06 px (was 0.21);
- wins vs classical DIC: still 12 of 15 (rep 0).
Now the CLI default. Not fixed: the crack zone itself (T04 0.301 px) and the Cambridge micropillar (30 -> 35 px RMS, nodes off by > 1 px 44 -> 28 %), where the DIS flow itself is wrong on 19 % of nodes. The Smith and owners'-pair numbers above were measured before this change.

## 2i. External data (2026-12-16)

`scripts/run_newdata.py` on three external sets (images not committed; results `results/newdata_*.csv`). No ground truth: the reference is classical IC-GN on every node started from the DIS flow (as a seeded DIC such as Ncorr does). Ours = GP-DIC with flow prior and raw-flow start.

| Data | Ours vs reference | Time ours / classical | Notes |
|---|---|---|---|
| Ncorr compact-tension crack pair (optical, half size) | 0.032-0.036 px, 0 % of nodes > 1 px | 6.5-8.3 s / 13.0 s | 52-53 crack nodes flagged; mean eyy 0.51-0.52 % vs 0.518 % |
| Ncorr sample12 open-hole CFRP plate, 12 images | 0.014 px mean | 1.9 s / 4.3 s per image | peak eyy at the hole (99th pct) 1.8 % vs 1.3 % in the last image; no crack flags |
| Cr2AlC micropillar, SEM, pre/post compression (Pürstl et al., doi 10.17863/CAM.58215, CC BY 4.0), half size | 30-35 px RMS, 28-44 % of nodes > 1 px | 34 s / 68 s | fails: up to 175 px discontinuous motion, DIS wrong on 19 % of nodes; classical DIC from a global shift also fails (77 px); confidence 0.05-0.06 |

`dic/icgn.py` now uses a pseudo-inverse for flat (saturated or blank) subsets, which the Ncorr images contain outside the ROI; results on our data are unchanged (the path is only taken when the matrix is singular).

## 2j. Automatic incremental mode and optical images with known truth (2026-12-17)

**Automatic switch** (`dic/api.py`, `LiveDIC(mode="auto")`, CLI default). After each image the field relative to the current reference is checked. A new reference (the current image) is taken when the median equivalent strain since the reference exceeds `auto_strain` = 5 % (the strain above which incremental mode was advised before) or when the median correlation of the measured subsets, crack-flagged subsets excluded, falls more than `auto_zncc_drop` = 0.05 below its value on the first image after the reference. The displacement since the first image is accumulated as in incremental mode. Both thresholds were fixed before scoring, not tuned on the test set. A first version used the 95th percentile of strain; it also switched in cases with a narrow band (T02-T09 at image 28) and cost up to 0.001 px, so it was replaced by the median before the full scoring.

Held-out set, 15 cases x 3 seeds, task interface with the current method (`live_ref_raw` vs `live_auto_raw`, `results/testset_summary*_auto.csv`): the switch happened only in T10 (15 % strain); T10 error 0.172 / 0.193 / 0.143 px in reference mode vs 0.126 / 0.125 / 0.125 px with the switch; all other 40 case-seed runs are identical to 4 decimals. Mean without T10 0.0344 px in both modes. Run times differ by noise only (3 scoring jobs in parallel).

**Optical camera images with known truth** (`scripts/download_stationary.py`, `scripts/run_stationary.py`, `results/stationary_optical.csv`). Zenodo record 13375616 (CC BY 4.0), Set 3, camera 0, images 0139-0149: a speckled tensile specimen that does not move. Evaluated on the speckled specimen only (local contrast mask, eroded by one subset), 7774 nodes, step 16 px, 31 px subsets, reference = first image:

| | Classical DIC | Ours |
|---|---|---|
| RMS displacement (truth 0), mean over 10 images | 0.0191 px | 0.0192 px |
| after removing the common shift of the whole scene (0.002-0.03 px, same for both) | 0.0107 px | 0.0109 px |
| RMS strain (truth 0) | 0.33 % | 0.15 % |
| subsets correlated | 100 % | 20 % |
| time per image | 9.3 s | 1.8 s |

The open-hole sequence was re-run with the raw-flow start: 0.011 px from classical DIC, 2.1 s vs 4.9 s per image; the peak-strain overestimate at the hole remains (1.9 vs 1.3 %). These are optical camera images of macroscopic specimens; no image taken through a light microscope was tested.
