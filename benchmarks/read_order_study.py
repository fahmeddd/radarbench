"""Does it matter from which end a line of antennas is read? Simulation for docs/validation.md, section 18.

The design was set beforehand (``tests/evidence/left_right/bar.json``, "simulation_of_the_read_order"). Two sources,
8 antennas half a wavelength apart, 27 snapshots. Every method answers the *same* samples twice: with the antennas
listed from left to right, and from right to left (then the answer's sign is flipped back). A pair counts as resolved
if both angles are within 3 degrees and at least half the true separation apart (``two_target_angle.resolved``).

    python benchmarks/read_order_study.py [trials] [output.json]
"""
from __future__ import annotations

import json
import sys
import warnings
from dataclasses import replace

import numpy as np

import radarbench as rb
from radarbench.angle import cfg_steering, estimate_angles
from radarbench.validation import raw_adc_awr1843 as gao
from radarbench.validation.angle_real import ALL_METHODS
from radarbench.validation.two_target_angle import remove_phase_ramp, resolved

METHODS = (
    "root_music (default)",
    "esprit_tls",
    "doatools_esprit",
    "esprit",
    "min_norm",
    "aml",
    "wsf",
    "cml",
    "doatools_bartlett",
)
#: Phase corrections (deg) fitted on the pedestrian recording, and the gains of the blind fit (docs section 11).
BOARD_PHASE_DEG = (0.0, 19.8, 2.3, 22.7, -6.3, 13.7, -3.7, 16.1)
BOARD_GAIN = (1.0, 1.234, 1.093, 1.678, 0.961, 1.182, 1.043, 1.614)
#: "board gains" is not in the design set beforehand: it was added to look for the cause of the change on the
#: recordings.
CASES = ("ideal", "random phases", "board phases", "board gains")


def channel_errors(case: str, rng) -> np.ndarray:
    if case == "random phases":
        return np.exp(1j * np.radians(rng.normal(0, 10, 8)))
    if case == "board phases":
        return 1 / remove_phase_ramp(np.exp(1j * np.radians(BOARD_PHASE_DEG)))
    if case == "board gains":
        return 1 / np.asarray(BOARD_GAIN)
    return np.ones(8)


def study(case: str, snr_db: float, trials: int, seed: int = 0) -> dict:
    """Per method: resolved shares for both orders and the paired difference with its 95 % interval."""
    rl = gao.waveform()
    lr = rb.TDMMIMO(base=replace(rl.base, rx_positions=None), n_tx=2)
    rng = np.random.default_rng(seed)
    ok = {m: np.zeros((trials, 2), bool) for m in METHODS}
    for i in range(trials):
        centre, sep = rng.uniform(-30, 30), rng.uniform(3, 9)
        truth = (centre - sep / 2, centre + sep / 2)
        cn = rng.standard_normal((4, 27, 8))
        s = (cn[0, :, :2] + 1j * cn[1, :, :2]) / np.sqrt(2)
        noise = (cn[2] + 1j * cn[3]) / np.sqrt(2) * 10 ** (-snr_db / 20)
        x = s @ cfg_steering(lr, np.array(truth)) * channel_errors(case, rng) + noise
        for m in METHODS:
            for j, (wf, sign) in enumerate(((lr, 1), (rl, -1))):
                try:
                    est = sign * np.asarray(estimate_angles(x, wf, 2, **ALL_METHODS[m]))
                except (np.linalg.LinAlgError, ValueError):
                    continue
                ok[m][i, j] = resolved(est, *truth)[0]
    out = {}
    for m, o in ok.items():
        d = o[:, 1].astype(float) - o[:, 0]
        half = 1.96 * d.std() / np.sqrt(trials)
        out[m] = {"left_to_right": o[:, 0].mean(), "right_to_left": o[:, 1].mean(), "difference": d.mean(),
                  "ci": [d.mean() - half, d.mean() + half], "answers_differ": float(np.mean(o[:, 0] != o[:, 1]))}
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    res = {}
    for case in CASES:
        for snr in (10.0, 20.0):
            r = res[f"{case}, {snr:g} dB"] = study(case, snr, n)
            for m, v in r.items():
                print(
                    f"{case:14s} {snr:4g} dB {m:22s} {v['left_to_right']:.3f} {v['right_to_left']:.3f}  "
                    f"{v['difference']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]  differ {v['answers_differ']:.3f}",
                    flush=True,
                )
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as f:
            json.dump({"trials": n, "cases": res}, f, indent=1)
