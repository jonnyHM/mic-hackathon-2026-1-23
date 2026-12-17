"""Held-out synthetic test set for challenge 1.23 (task PDF Sections 6-7).

Every case is a load sequence (frame 0 = unloaded reference) rendered by dic.synth with its own seed (>= 100;
seeds 0 and 1 were used for tuning and calibration and are not in the test set). The ground truth is the
analytic field of dic.synth.displacement, so it is exact at any point; the files also store it on an 8 px
node grid (margin 28 px) for convenience. Displacements are *material* displacements: SEM scan distortion
moves the image but not the material, so a method that reports the distortion is scored as wrong.
"""
from __future__ import annotations

import numpy as np

from .synth import SeqParams

N_FRAMES = 31
NO_BAND = dict(BAND_PEAK=0.0)
NO_CRACK = dict(CRACK_OPEN=0.0)

# name: (description, SeqParams overrides)
CASES = {
    "T01_uniform": ("Uniform tension to 1 % (eyy = -0.3 exx), small rigid drift. Sanity case.",
                    dict(**NO_BAND, **NO_CRACK)),
    "T02_band": ("Inclined localisation band (shear band / necking), extra peak strain 8 %, width 14 px.",
                 dict(**NO_CRACK)),
    "T03_crack": ("Crack from the top edge, opening up to 4 px (displacement jump), uniform tension.",
                  dict(**NO_BAND)),
    "T04_combined": ("Uniform tension + band + crack + drift (the tuning scenario, new speckle and seed).", {}),
    "T05_noise_high": ("T04 with 3 % Gaussian noise (instead of 1 %).", dict(noise=0.03)),
    "T06_blur_focus": ("T04 with focus drift: Gaussian blur growing to sigma 1.5 px at full load.",
                       dict(blur_max=1.5)),
    "T07_brightness": ("T04 with strong brightness/contrast drift: gain +40 %, offset +15 % (some clipping).",
                       dict(gain_drift=0.4, offset_drift=0.15)),
    "T08_sem_drift_scan": ("T04 with SEM-like disturbances: drift 0.5 px/frame random walk, row-wise "
                           "sinusoidal scan distortion 0.3 px, per-row jitter 0.1 px (new every frame).",
                           dict(DRIFT_STEP=0.5, scan_wave=0.3, scan_jitter=0.1)),
    "T09_pattern_loss": ("T04 with a 40 px patch whose speckle contrast fades to zero from load 0.5 "
                         "(detaching pattern). Expected: low confidence there.",
                         dict(loss_radius=40.0, loss_x=0.75, loss_y=0.7)),
    "T10_large_deformation": ("Uniform 15 % tension, band peak 30 %, no crack: needs incremental tracking.",
                              dict(EXX_MAX=0.15, BAND_PEAK=0.30, **NO_CRACK)),
    "T11_fine_speckle": ("T04 with small dots (sigma 1.2 px, density 0.06 /px^2), e.g. low magnification.",
                         dict(speckle_radius=1.2, speckle_density=0.06)),
    "T12_coarse_speckle": ("T04 with large dots (sigma 3.5 px, density 0.009 /px^2), e.g. high magnification.",
                           dict(speckle_radius=3.5, speckle_density=0.009)),
    "T13_precursor_crack": ("Crack preceded by a growing process zone (extra strain up to 3 % over 25 % of the "
                            "load) at its future mouth; no band. Tests crack early warning lead time.",
                            dict(precursor=0.03, **NO_BAND)),
    "T14_weak_spots": ("Uniform tension + three soft spots whose extra strain grows to 1-3 %, starting at "
                       "different loads; no band, no crack. Tests weak-spot detection and false alarms.",
                       dict(weak_spots=((0.25, 0.7, 12.0, 0.03, 0.2), (0.7, 0.3, 18.0, 0.015, 0.4),
                                        (0.6, 0.75, 10.0, 0.02, 0.6)), **NO_BAND, **NO_CRACK)),
    "T15_everything": ("All disturbances at once: band + crack with process zone + one weak spot, 2 % noise, blur to "
                       "sigma 1 px, gain +30 % / offset +10 %, SEM drift 0.5 px/frame, scan distortion 0.3 px + "
                       "jitter 0.1 px, and a 40 px patch of fading pattern. Added 2026-12-15 PM, scored once.",
                       dict(precursor=0.03, weak_spots=((0.85, 0.3, 12.0, 0.02, 0.4),), noise=0.02, blur_max=1.0,
                            gain_drift=0.3, offset_drift=0.1, DRIFT_STEP=0.5, scan_wave=0.3, scan_jitter=0.1,
                            loss_radius=40.0, loss_x=0.75, loss_y=0.7)),
}


def case_params(name: str, rep: int = 0) -> SeqParams:
    """rep 0 = the original held-out case (seed 100 + i). rep >= 1 = replicate: seed 1000 * rep + 100 + i (new
    speckle, noise, drift) and, unless the case fixes them, a new band position/angle and crack position."""
    i = list(CASES).index(name)
    kw = dict(CASES[name][1])
    if rep == 0:
        return SeqParams(seed=100 + i, n_frames=N_FRAMES, **kw)
    seed = 1000 * rep + 100 + i
    rng = np.random.default_rng(seed)
    kw.setdefault("BAND_X", float(0.62 + rng.uniform(-0.06, 0.06)))
    kw.setdefault("BAND_ANGLE", float(20.0 + rng.uniform(-8, 8)))
    kw.setdefault("CRACK_X", float(0.30 + rng.uniform(-0.06, 0.06)))
    return SeqParams(seed=seed, n_frames=N_FRAMES, **kw)


# Demo sequence (not part of the scored test set): band + crack preceded by a process zone + one weak spot,
# and focus drift in the last frames, so all four live applications of the task PDF occur in one test.
DEMO = dict(precursor=0.03, weak_spots=((0.72, 0.78, 12.0, 0.02, 0.35),), blur_max=0.6, n_frames=41)


def demo_params() -> SeqParams:
    return SeqParams(seed=200, **DEMO)
