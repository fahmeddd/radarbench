"""Does the TI reader get range and velocity right on a real board? Two public recordings sets of a TI IWR6843 with TI's
DCA1000 capture card (docs/validation/25_a_real_ti_board.md):

* **seated** (doi 10.5281/zenodo.23762780, CC BY 4.0): a person sits at a measured distance.
* **walkers** (doi 10.5281/zenodo.25006900, CC BY 4.0): people walk or run toward the radar.

Put the ``..._Raw_0.bin`` and ``..._LogFile.txt`` files of each recording into ``<RADARBENCH_DATA_DIR>/ti_iwr6843``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from radarbench.devices import open_recording
from radarbench.pipeline import RadarPipeline

SEATED = {  # recording: stated distance from the radar to the chest, m
    "S1-R32": 1.0,
    "S1-R33": 1.5,
    "S1-R34": 2.0,
    "S1-R05": 1.0,
    "S1-R10": 2.0,
    "S1-R04": 1.0,
    "S1-R11": 2.0,
}
WALKERS = tuple(f"adc_data_P{p:02d}_{what}0" for p in range(2, 7) for what in ("Walking", "Running"))  # P01 was for practice


def files(root) -> dict[str, Path]:
    """The recordings found under ``root``, by name (``S1-R32``, ``adc_data_P02_Walking0``)."""
    out = {}
    for f in sorted(Path(root).glob("ti_iwr6843/*_Raw_0.bin")):
        name = f.name.removesuffix("_Raw_0.bin")
        out[name.split("_")[0] if name.startswith("S") else name] = f
    return out


def breathing_distance(frames, wf, period: float) -> float:
    """Where somebody breathes: the nearest range whose echo changes at 0.1-0.6 Hz with at least a quarter of the largest
    such change. ``frames`` are raw cubes, ``period`` seconds apart."""
    x = np.array([f.mean(1) for f in frames])  # average the chirps of a frame
    n = x.shape[-1]
    spec = np.fft.fft(x * np.hanning(n), 8 * n, axis=-1)
    r = np.arange(8 * n) * wf.range_resolution / 8
    slow = np.abs(np.fft.fft((spec - spec.mean(0)) * np.hanning(len(spec))[:, None, None], axis=0)) ** 2
    f = np.abs(np.fft.fftfreq(len(spec), period))
    p = slow[(f >= 0.1) & (f <= 0.6)].sum((0, 1)) * ((r > 0.3) & (r < 0.95 * wf.max_range))
    peaks = [i for i in range(1, len(p) - 1) if p[i - 1] < p[i] >= p[i + 1] and p[i] > p.max() / 4]
    return float(r[peaks[0]])


def seated_distance(path, seconds: float = 20.0) -> float:
    """:func:`breathing_distance` of the first ``seconds`` of a recording."""
    raws, wf, period = [], None, None
    for f in open_recording(path, device="ti-dca1000"):
        if f.meta["frame_number"] == 1:
            period = f.t
        if period and f.t >= seconds:
            break
        raws.append(f.raw)
        wf = f.waveform
    return breathing_distance(raws, wf, period)


def approach(path) -> dict:
    """Follow a person who comes toward the radar and compare two independent speeds in windows of 0.8 s: the Doppler
    velocity, and how fast the measured range changes.

    Echoes that also bounced off the room make weaker copies behind the person, so the person is followed backward from
    the closest point, where they outshine every copy. Returns ``t``, ``range``, ``velocity`` per frame and ``windows``, one
    row ``(start, slope of range, mean Doppler velocity)`` for each window with a slope beyond 0.5 m/s.
    """
    frames, pipe = [], None
    for f in open_recording(path, device="ti-dca1000"):
        pipe = pipe or RadarPipeline(f.waveform)
        # moving at human speeds, and beyond the transmitter's own leakage
        d = [q for q in pipe.process(f.raw).detections if 0.25 < abs(q.velocity) < 6 and 0.4 < q.range < 8]
        frames.append((f.t, d))
    rows, last, lost = [], None, 0
    for t, d in frames[::-1]:
        if last is None and d:
            last = max(d, key=lambda q: q.snr_db).range
        near = [q for q in d if abs(q.range - last) < 0.4 + 0.1 * lost] if last is not None else []
        if not near:
            lost += 1
            if lost > 6:
                break
            continue
        g = np.array([10 ** (q.snr_db / 10) for q in near])  # a person is wide: the strength-weighted middle
        last, lost = float(g @ [q.range for q in near] / g.sum()), 0
        rows.append((t, last, float(g @ [q.velocity for q in near] / g.sum())))
    t, r, v = np.array(rows[::-1]).T
    windows = []
    for t0 in np.arange(0, 3.21, 0.4):
        k = (t >= t0 - 1e-6) & (t < t0 + 0.8 - 1e-6)
        if k.sum() >= 6:
            windows.append((t0, np.polyfit(t[k], r[k], 1)[0], v[k].mean()))
    w = np.array(windows).reshape(-1, 3)
    return {"t": t, "range": r, "velocity": v, "windows": w[np.abs(w[:, 1]) > 0.5]}


def score(results) -> dict:
    """The marks of the exam over several :func:`approach` results."""
    w = np.concatenate([q["windows"] for q in results])
    gap = np.abs(w[:, 2] - w[:, 1])
    return {
        "windows": len(w),
        "same_direction": float((w[:, 1] * w[:, 2] > 0).mean()),
        "speed_difference": float(np.median(gap)),
        "relative": float(np.median(gap / np.abs(w[:, 1]))),
        "approaching": sum(np.median(q["velocity"]) < 0 for q in results),
    }
