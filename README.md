# AIDIC (Adaptive Inference DIC): live digital image correlation (DIC) with one uncertainty map (challenge 1.23)

Machine Learning for Microscopy Hackathon 2026, challenge 1.23 (Saarland group): AI-based displacement and strain measurement as a fast alternative to digital image correlation (DIC).

**Team:** Jonathan Hadji-Minaglou, Benjamin Rotonnelli, Mohamed Lahouij, Heba Elmaghrabi.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jonnyHM/mic-hackathon-2026-1-23/blob/main/notebooks/demo.ipynb) **Quick start:** `notebooks/demo.ipynb` runs on a free Colab processor (CPU) in about 2 minutes: classical DIC vs ours on a synthetic sequence with exact ground truth, then on a bundled public electron-microscope image pair (Smith et al. 2026, CC BY 4.0, `data/sample/`). No private images or weights.

**In short.** For every new scanning electron microscope (SEM) image our method gives the displacement and strain field and a 0-1 confidence map. One uncertainty map then decides three things:
- where to compute: classical DIC only where unsure;
- where an SEM would rescan at full quality (tested in simulation);
- when to warn that a crack is coming.

On held-out tests it is as accurate as classical DIC or better, in about 2.5x less runtime (629 vs 1603 ms per image), and it warns of a crack 6 images before it opens.

## The problem

Classical DIC solves one optimisation per measurement point per image, so it is slow and gives no confidence. In the owners' SEM data, one 1000x frame takes 30.4 min to scan (image metadata), so the scan, not the computation, is the real bottleneck. Automated in-situ SEM testing confirms this: collecting full image matrices for high-resolution DIC over mm² areas and several load steps "would take weeks to complete even with automation", and scan-line displacement produces pseudo-strains (Smith et al., Ultramicroscopy 280 (2026) 114244, doi [10.1016/j.ultramic.2025.114244](https://doi.org/10.1016/j.ultramic.2025.114244)). Their system automates the stage, focus and region tracking; ours is complementary and decides where to scan and compute. Fusing a deep-learning DIC with subset DIC by a local quality measure is published (Liu, Zhao and Pan, Acta Mech. Sin. 43, 760833, 2027: both run on the whole pair, the lower intensity residual wins per pixel); what is new here is one calibrated uncertainty map that skips computation, steers the SEM rescan and warns, carried from image to image (prior art in [docs/DETAILS.md](docs/DETAILS.md)).

## The method in plain words

1. **Fast first guess.** Optical flow plus a Gaussian process (GP) carried from the previous image predicts the field and how unsure it is at every point. A small trained network can give the first guess instead.
2. **Fix the SEM scan.** Line-by-line scan shifts are removed.
3. **Compute only where unsure.** Classical DIC runs only where the uncertainty is high, where the motion changed, or where the image match is poor (cracks, lost pattern). Everything else keeps the fast value.
4. **Confidence.** The uncertainty becomes a 0-1 confidence per point, calibrated on separate data.
5. **Warn and focus.** Local strain above the background, scaled by its uncertainty, gives an alarm and a forecast. The flagged regions are where an SEM would rescan at full quality (simulation).

## Headline results

Synthetic image sequences with an exact known displacement field. Error = root-mean-square (RMS) displacement error in pixels; time = per image on a 4-core CPU in Python (`demo_compare/data.json`, `results/`).

| Situation | Classical DIC | Ours |
|---|---|---|
| Smooth 1 % tension | 0.009 px, 1491 ms | 0.008 px, 494 ms |
| Shear band | 0.048 px, 1516 ms | 0.036 px, 732 ms |
| Crack | 0.010 px, 1547 ms | 0.011 px, 577 ms |
| 3 % image noise | 0.060 px, 2364 ms | 0.050 px, 1190 ms |
| SEM scan distortion (row correction in both) | 0.097 px, 1796 ms | 0.088 px, 833 ms |
| Large load steps (5 % strain, 2 px drift; classical DIC without optical-flow start) | 0.300 px, 2379 ms | 0.041 px, 1200 ms |

Scan-distortion row: both methods use the same row-wise scan correction (`results/testset_summary_final_T08_sem_drift_scan.md`); without it both are at about 0.30 px. Classical DIC here means 31 px subsets, reference mode, started from the previous image's result.

- **Held-out test set** (15 cases, settings frozen before scoring): lower error than classical DIC in 11 of 14 cases over 3 random seeds (12 of 15 in the single frozen run). Mean over 13 cases, 3 seeds each: 0.0348 ± 0.0017 px vs 0.0428 ± 0.0005 px, 629 vs 1603 ms per image (95 % confidence interval). The mean leaves out T10 (15 % strain, reported on its own: 0.17 px vs 20.2 px, because classical DIC loses track and would dominate any mean) and T15 (added after the 3-seed runs and scored once).
- **Early warning:** the precursor crack is flagged 6 images before it opens, with 0 false alarms in the cases without damage.
- **Real SEM textures** (real image crops deformed with a known field, 2 px drift and scan distortion): classical DIC loses track (1.5-11 px), ours stays at 0.14-0.73 px.
- **Real open SEM data** (Smith et al. 2026, Zenodo 10.5281/zenodo.16633511, CC BY 4.0; titanium, nano-speckle, 3 held-out fields x 9-11 load steps, no ground truth, so full DIC is the reference): ours gives the same mean strain as full DIC (within 0.003 percentage points on 2 fields) at 6.4-7.0 s vs 11.6-14.0 s per 2048 x 2048 image. On the third field the two disagree at the 4 steps with 73-81 px shifts; not resolved.
- **Network trained on a graphics processor (GPU)** (100 min on Colab): lower error than the original network in 14 of 15 held-out cases (mean 0.038 vs 0.047 px, without T10) and on all 3 Smith fields (0.032-0.037 vs 0.048-0.056 px from full DIC); its 90 % bound holds for 95-97 % of nodes on Smith data vs 82-88 %. It fails at 15 % strain (T10: 4.3 px), where the GP-DIC path stays at 0.17 px. The weights are in the repository (`models/aidic_gpu.pt`); the training images are not.
- **Scan less:** a fast frame everywhere plus full-quality boxes where flagged would cut the SEM frame from 30.4 to 13.3 min, a 56 % saving (simulation; assumes scan time proportional to area x line averages). With one full frame every 5th image, damage that starts outside the boxes is still caught at most 1 image late, at a 43-68 % saving (the focus box is extended along a flagged crack so the growing tip stays inside).
- **Scan replay on the owners' real 1000x pair** (row-by-row simulation with the measured drift path replayed in time): 10 line averages instead of 40 give the same DIC result as the full 40x scan (0.034 px) in 25 % of the scan time. On this pair the rescan boxes did not help: a box scanned minutes later is offset by about 1 px of drift (0.07 px after aligning each box), so the saving comes from the fast pass.
- **Automatic switch to incremental mode** (`--mode auto`, now the default): a new reference image is taken when the median strain since the reference exceeds 5 % or the median correlation of the measured subsets (cracks excluded) drops by more than 0.05. On the held-out set it switched only in the 15 % strain case, which improved from 0.17 to 0.13 px (3 seeds: 0.17 to 0.12-0.13 px); all other 40 case-seed runs are unchanged (`results/testset_summary*_auto.csv`).
- **Optical camera images with known truth** (Zenodo record 13375616, CC BY 4.0: 11 images of a speckled tensile specimen that does not move, so the true displacement change and strain are zero): ours 0.019 px RMS (0.011 px after removing a common shift of the whole scene of 0.002-0.03 px) vs 0.019 px (0.011) for classical DIC, using 20 % of the subsets, 1.8 s vs 9.3 s per 2048 x 1200 px crop; strain noise 0.15 % vs 0.33 % (`results/stationary_optical.csv`, `scripts/download_stationary.py`).
- **Other optical camera data** (Ncorr samples, no ground truth; reference = classical DIC started from the optical flow): compact-tension crack pair, 0.032 px from the reference, 1.6x faster, crack nodes flagged; open-hole carbon-fibre composite plate (12 images), 0.014 px, 2.3x faster, peak strain at the hole overestimated (1.8 vs 1.3 %).

**Limits.**
- The classical DIC baseline uses 31 px subsets in reference mode. With 17 px subsets classical DIC is about twice as accurate in shear bands (0.064 vs 0.140 px on T04), so our gain there depends on the subset size. In smooth regions ours is slightly less accurate (0.013 vs 0.010 px on T02). At 15 % strain an incremental classical DIC would also keep track.
- Run times were measured with each method running alone on a 4-core CPU. On a busy CPU the speed-up shrinks and can disappear.
- Ground truth exists for the synthetic data and for the stationary optical images (zero motion only); the real SEM pairs have no ground truth.
- Weak spots are flagged late.
- Very large, discontinuous motion fails: on a Cr2AlC micropillar before/after compression (SEM, Pürstl et al., Cambridge, doi 10.17863/CAM.58215, CC BY 4.0; up to 175 px) ours is 30-35 px off (confidence correctly low, 0.06); only classical DIC started node by node from the optical flow tracks it.
- The scan saving is a simulation; no microscope was controlled. On the real pair our absolute confidence rule flags 67-77 % of nodes (confidence is not calibrated on real SEM images).
- The GPU-trained network fails at 15 % strain; large strains stay on the GP-DIC path (0.13 px with the automatic switch). A version trained with large strains fixes this (0.21 px) but is less accurate at normal strains (0.045 vs 0.038 px).
- The 15 % strain test case (T10) was re-rendered on 2026-12-16 after a generator fix (too small speckle margin at the image edge); our scores changed by less than 0.01 px (classical DIC 24.9 -> 26.7 px).
- Light microscope: tested on optical camera images of macroscopic specimens (stationary set above, Ncorr samples), not on images taken through a light microscope. The test-machine table (force, crosshead, timestamp) is joined to the results table, not used in the computation.
- Speed: results are ready in 0.5-10 s per image, far below an SEM frame time (30.4 min); camera frame rates (several images per second) were not tested.

## Run it on your own computer
Tested from a clean clone on Linux (Python 3.13, 4 CPU cores, 15 GB memory, no GPU) on 17 Dec 2026; the commands are the same on Windows (PowerShell lines given). No GPU is needed. RAM: 4 GB is enough for the demo and the test set. Disk: about 0.7 GB for the repository, of which 160 MB are the two synthetic training sets `data/trainset_speckle_part1.npz` and `_part2.npz` (2000 image pairs each, made by `scripts/make_trainset.py`, split in two to stay under GitHub's 100 MB file limit; only needed to retrain the network); the Python packages take about 6 GB on Linux because pip's default PyTorch includes GPU libraries (much less on Windows and macOS). Needs Python 3.12 or 3.13 (the pinned numpy 2.5.5 has no build for older versions) and `git`.

**1. Set up** (about 1 min plus downloads)
```bash
git clone https://github.com/jonnyHM/mic-hackathon-2026-1-23.git
cd mic-hackathon-2026-1-23
python3 -m venv .venv && source .venv/bin/activate      # Windows: py -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt                          # exact versions we tested
pip install -e .                                         # installs the `aidic` command
```

**2. Quick start** (about 10 s, bundled synthetic sample, no download)
```bash
aidic demo --out results_demo
```
Expected: four images processed (0.3-0.8 s each on an idle 2-4 core CPU), then `results_demo/index.html` (open it in a browser; on Windows `start results_demo\index.html`) and `results_demo/summary.csv` with one row per image (mean strain, mean confidence 0.98 for the first two images, then 0.64 and 0.53 as strain concentrates and a crack opens in images 3 and 4, warnings).

**3. Your own images**

```powershell
aidic run   --ref ref.tif --cur img1.tif img2.tif --pixel-size 0.03722 --out results
aidic watch --ref ref.tif --dir C:\SEM\run1 --pixel-size 0.03722 --out results   # live: each new image as it is saved
```

Output per image: u, v (px and µm), strains exx, eyy, exy (small strain) and Exx_GL, Eyy_GL, Exy_GL (Green-Lagrange, for large deformations), principal strains e1, e2, von Mises equivalent strain, a 0-1 confidence map, crack and warning maps (`.npz`), the runtime in ms, a picture with the fields over the image (`.png`), a comma-separated values (CSV) row and an HTML web-page overview.
`--pixel-size` is in µm per pixel. Useful options: `--roi mask.png` (non-zero = inside) or `--roi roi.csv` (polygon, one `x,y` vertex in px per line), `--test-data machine.csv` (force, crosshead, timestamp: each row is copied into `summary.csv`, matched by an `image` or `file` column, otherwise by order), `--mode incremental` (compare each image with the previous one, for large strains), `--crop-bottom 60` (cut the SEM info bar), `--smooth 1` (noisy images), `--step` and `--subset` (node spacing and subset size in px; defaults 16 and 31), `--no-scan-correct`. `aidic run -h` lists all.

Notebook demo with plots (synthetic data, runs on a CPU in a few minutes): [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

## Reproduce the numbers

- Held-out test set: committed in `data/testset/` (regenerate: `python scripts/make_testset.py`); score: `python scripts/score_testset.py --methods gp_dic_flowprior_raw_scan,full_dic_warm_scan` (the reported method and classical DIC, both with the row-wise scan correction; about 16 min on 4 cores; prints one line per image and writes `results/testset_summary.md` and `.csv`, overwriting the committed table with these two methods).
- Real open data (Smith et al. 2026, CC BY 4.0): `pip install remotezip`, `python scripts/download_smith2026.py` (about 95 MB), then `python scripts/run_smith2026.py F55` (also `F26`, `F95`).
- Network: the original network `models/aidic.pt` is in the repository and is used by `ai_dic*` methods. The GPU networks are in the repository too (`models/aidic_gpu.pt`, `models/aidic_gpu_ls.pt`; score with `--methods ai_dic_gpu_scan,ai_dic_gpu_ls_scan`). Their training images (our own SEM images and the challenge owners' reference images) are not published. Recipe to retrain a similar network on a free Colab GPU: open `notebooks/colab_train_aidic.ipynb`, or run `python scripts/train_aidic.py --textures both --crack-gap --sem-aug --minutes 100 --n_train 20000 --tag _gpu` with `--extra-tex data/real/smith2026_textures` after `python scripts/download_smith2026.py --textures` (open textures; ours also used the challenge owners' two reference images and our private images, which are not in the repository, so a retrained network will differ). Then score with `--methods ai_dic_gpu_scan`.
- Every command and result file: [docs/DETAILS.md](docs/DETAILS.md) section 8.

## Repository

- `dic/`: the method. `api.py` is the live interface, `adaptive.py` the GP-guided DIC, `learn.py` the network, `warning.py` the early warning, `cli.py` the `aidic` command.
- `scripts/`: every experiment and score.
- `results/`: the numbers behind every claim.
- `notebooks/`: the quick-start demo (Colab badge above), plus Colab GPU training.
- `data/sample/`: three 1024 x 1024 px public SEM crops for the demo (Smith et al. 2026, CC BY 4.0; attribution in its README).
- **[docs/DETAILS.md](docs/DETAILS.md)**: full results, all robustness cases, the 20+ ideas tried and rejected, prior art and reproduction commands.

The owners' SEM images and our own SEM images are not in the repository.

## Acknowledgements

AI use: Claude (Anthropic) assisted with coding and refined the texts.
