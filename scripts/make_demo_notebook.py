"""Builds notebooks/demo.ipynb (quick start: synthetic data with exact ground truth + bundled public SEM crops,
Smith et al. 2026, CC BY 4.0) and executes it so GitHub shows the outputs. Runs on a free Colab CPU in a few minutes.
python scripts/make_demo_notebook.py"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# AI-DIC demo: classical DIC vs uncertainty-guided DIC\n"
       "Synthetic SEM-like load sequence with an **exact** displacement field (uniform tension, a localisation band, "
       "a crack preceded by a process zone, drift, noise, row-wise scan distortion). Runs on a CPU in about 2 minutes.\n\n"
       "* **Classical**: full subset DIC (ZNCC + IC-GN) at every node, warm-started from the previous frame.\n"
       "* **Ours**: optical-flow prior + GP carried across frames; IC-GN only where the uncertainty map says so; "
       "per-node confidence, crack flags and early warning.\n\n"
       "Section 4 runs the same code on a bundled public SEM image pair (Smith et al. 2026, CC BY 4.0). "
       "No private images or private network weights are used."),
    md("## 0. Setup (only needed on Google Colab)\n"
       "Clones the repository into the Colab machine. Colab already has numpy, scipy, OpenCV, scikit-image and "
       "matplotlib."),
    code("import os, sys, subprocess\n"
         "if 'google.colab' in sys.modules and not os.path.isdir('dic'):\n"
         "    if not os.path.isdir('mic-hackathon-2026-1-23'):\n"
         "        subprocess.run(['git', 'clone', '-q', '--depth', '1',\n"
         "                        'https://github.com/jonnyHM/mic-hackathon-2026-1-23.git'], check=True)\n"
         "    os.chdir('mic-hackathon-2026-1-23')\n"
         "print(os.getcwd())"),
    code("import sys, time\nfrom pathlib import Path\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\n"
         "from dic.synth import SeqParams, make_sequence, displacement, load_of\nfrom dic.fields import Grid\n"
         "from dic.bench import run\nfrom dic.api import LiveDIC\nfrom dic.bench import load_cfg"),
    md("## 1. Make the sequence (ground truth known at every point)"),
    code("p = SeqParams(H=384, W=384, n_frames=21, seed=200, DRIFT_STEP=0.3, noise=0.015, scan_wave=0.2,\n"
         "              scan_jitter=0.05, precursor=0.03, CRACK_T0=0.6)\n"
         "frames, p = make_sequence(p)\nprint(frames.shape, frames.dtype)\n"
         "fig, ax = plt.subplots(1, 2, figsize=(8, 4))\n"
         "for a, n in zip(ax, (0, len(frames) - 1)):\n"
         "    a.imshow(frames[n], cmap='gray'); a.set_title(f'frame {n} (load {load_of(n, p):.2f})'); a.axis('off')\n"
         "plt.tight_layout()"),
    md("## 2. Score both methods against the ground truth\n"
       "Error = RMS distance between measured and true displacement over all nodes outside the open crack."),
    code("g = Grid(H=p.H, W=p.W)\n"
         "res = {name: run(m, frames, p, g) for name, m in\n"
         "       [('classical DIC', 'full_dic_warm_scan'), ('ours', 'gp_dic_flowprior_raw_scan')]}\n"
         "for k, rr in res.items():\n"
         "    print(f\"{k:14s} mean error {np.mean([r['disp_rmse_all'] for r in rr]):.4f} px, \"\n"
         "          f\"mean runtime {np.mean([r['ms'] for r in rr]):.0f} ms, \"\n"
         "          f\"subsets correlated {100*np.mean([r['frac_subsets'] for r in rr]):.0f} %\")"),
    code("fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))\n"
         "for (k, rr), c in zip(res.items(), ('0.45', '#1f3a68')):\n"
         "    f = [r['frame'] for r in rr]\n"
         "    ax[0].plot(f, [r['disp_rmse_all'] for r in rr], 'o-', ms=3, color=c, label=k)\n"
         "    ax[1].plot(f, [r['ms'] for r in rr], 'o-', ms=3, color=c, label=k)\n"
         "ax[0].set(xlabel='frame', ylabel='displacement error, RMS (px)', ylim=(0, None))\n"
         "ax[1].set(xlabel='frame', ylabel='runtime per frame (ms, CPU)', ylim=(0, None))\n"
         "ax[0].axvline(p.CRACK_T0 * (p.n_frames - 1), color='0.7', ls='--', lw=1); ax[0].text(p.CRACK_T0 * (p.n_frames - 1), 0, ' crack opens', color='0.5', va='bottom')\n"
         "for a in ax: a.legend(frameon=False); a.spines[['top', 'right']].set_visible(False)\n"
         "plt.tight_layout()"),
    md("## 3. The live API: strain, confidence, crack flags and early warning\n"
       "`LiveDIC` is what the CLI (`aidic run / watch`) calls for every new image."),
    code("live = LiveDIC(frames[0], pixel_size_um=0.037, cfg=load_cfg(flow='always', flow_prior=True, raw_start=True))\n"
         "first_alarm = None\n"
         "for n in range(1, len(frames)):\n"
         "    out = live(frames[n])\n"
         "    if first_alarm is None and out['warning'].any():\n"
         "        first_alarm = n\n"
         "print('first warning at frame', first_alarm, '; crack opens at frame', int(np.ceil(p.CRACK_T0 * (p.n_frames - 1))))\n"
         "gx, gy = out['grid_x'], out['grid_y']; ext = [gx[0], gx[-1], gy[-1], gy[0]]\n"
         "fig, ax = plt.subplots(1, 3, figsize=(13, 4))\n"
         "for a in ax: a.imshow(frames[-1], cmap='gray', extent=[0, p.W, p.H, 0]); a.set_xlabel('x (px)')\n"
         "ax[0].set_ylabel('y (px)')\n"
         "im = ax[0].imshow(out['eeq'] * 100, extent=ext, alpha=0.75); fig.colorbar(im, ax=ax[0], label='equivalent strain (%)')\n"
         "im = ax[1].imshow(out['confidence'], extent=ext, cmap='magma', vmin=0, vmax=1, alpha=0.8)\n"
         "fig.colorbar(im, ax=ax[1], label='confidence P(|error| < 0.05 px)')\n"
         "cy, cx = np.nonzero(out['crack']); ax[2].scatter(gx[cx], gy[cy], s=8, c='r', marker='s', label='crack flag')\n"
         "wy, wx = np.nonzero(out['warning']); ax[2].scatter(gx[wx], gy[wy], s=8, c='#f0c020', label='strain warning')\n"
         "ax[2].legend(loc='lower right', fontsize=8)\n"
         "ax[0].set_title('strain, last frame'); ax[1].set_title('confidence'); ax[2].set_title('crack flags and warnings')\n"
         "plt.tight_layout()"),
    md("## 4. Real SEM images (public sample)\n"
       "Two 1024 x 1024 px crops of a titanium alloy with nano-speckle, before loading and at load step 68 "
       "(Smith et al., Ultramicroscopy 280 (2026) 114244; data doi 10.5281/zenodo.16633511, CC BY 4.0; see "
       "`data/sample/README.md`). There is no ground truth, so full classical DIC is the reference."),
    code("from PIL import Image\n"
         "from dic.adaptive import AdaptiveGPDIC\nfrom dic.fields import FullDIC, strain_from_grid\n"
         "ref = np.array(Image.open(ROOT / 'data/sample/smith2026_F55_step00_crop.png'))\n"
         "cur = np.array(Image.open(ROOT / 'data/sample/smith2026_F55_step68_crop.png'))\n"
         "gr = Grid(H=ref.shape[0], W=ref.shape[1], step=16, margin=48)\n"
         "full = FullDIC(ref, gr, M=15, warm=False, radius=12)(cur)\n"
         "ours = AdaptiveGPDIC(ref, gr, load_cfg(flow='first', flow_prior=True, raw_start=True))(cur)\n"
         "ok = full['zncc'] >= np.quantile(full['zncc'], 0.1)\n"
         "d = np.hypot(ours['U'] - full['U'], ours['V'] - full['V'])[ok]\n"
         "ef = strain_from_grid(full['U'], full['V'], 16)[0]; eo = strain_from_grid(ours['U'], ours['V'], 16)[0]\n"
         "print(f\"full DIC {full['ms']/1e3:.1f} s, ours {ours['ms']/1e3:.1f} s ({100*ours['n_subsets']/gr.n:.0f} % of subsets)\")\n"
         "print(f'difference to full DIC: RMS {np.sqrt(np.mean(d**2)):.3f} px; mean exx {np.nanmean(ef[ok])*100:.3f} % vs {np.nanmean(eo[ok])*100:.3f} %')\n"
         "ext = [gr.xs[0], gr.xs[-1], gr.ys[-1], gr.ys[0]]; v = np.nanpercentile(np.abs(ef), 98) * 100\n"
         "fig, ax = plt.subplots(1, 3, figsize=(13, 4))\n"
         "ax[0].imshow(cur, cmap='gray'); ax[0].set_title('load step 68 (crop)')\n"
         "for a, e, t in ((ax[1], ef, 'exx, full DIC (%)'), (ax[2], eo, 'exx, ours (%)')):\n"
         "    im = a.imshow(e * 100, extent=ext, cmap='RdBu_r', vmin=-v, vmax=v); a.set_title(t); fig.colorbar(im, ax=a)\n"
         "for a in ax: a.set_xlabel('x (px)')\nax[0].set_ylabel('y (px)')\nplt.tight_layout()"),
    md("## 5. Your own images\n"
       "```bash\npip install -e .\naidic run --ref ref.tif --cur img_001.tif img_002.tif --out results --pixel-size 0.03722\n"
       "aidic watch --ref ref.tif --dir incoming/ --out results     # live: processes new files as they arrive\n```\n"
       "or in Python: `LiveDIC(ref, pixel_size_um=...)(cur)` returns u, v (px and um), exx, eyy, exy, e1, e2, "
       "equivalent strain, confidence, crack flags, warnings, forecast and runtime."),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                "language": "python"}})
out = ROOT / "notebooks" / "demo.ipynb"
out.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=1800, resources={"metadata": {"path": str(out.parent)}}).execute()
nbf.write(nb, out)
print("wrote", out)
