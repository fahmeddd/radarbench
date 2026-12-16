"""CFAR false-alarm rates down to 1e-6 on real receiver noise, from two radars' raw data.

What this checks, and why it matters
------------------------------------
A CFAR detector promises a false-alarm rate: with ``pfa=1e-6`` one noise-only cell in a million
should cross its threshold. That promise rests on a model of the noise (power in a cell follows a
Gamma distribution with K "looks", K = the number of channels added up) and on the noise level being
even across the training window. Simulation checks the maths; only real noise shows whether real
receivers behave like the model far out in the tail, where 1e-6 lives.

To measure a rate that small you need cells that hold *nothing but noise*, and many of them (to
see ~10 false alarms at 1e-6 you must score ~10 million cells). Both radars here offer such cells
for a physical reason: they look at slow scenes (people walking, a cyclist, a slow car) but can
measure much faster speeds, so map cells at high radial speed cannot hold an echo of anything in
the scene. Every rate comes with an exact (Clopper-Pearson) 95 % confidence interval, and K is
fixed by the number of channels summed (theory), never fitted to the scored cells.

The data
--------
* **TI AWR1843 raw ADC** (Gao et al., see :mod:`radarbench.validation.raw_adc_awr1843`): 77 GHz,
  8 virtual channels summed, so **K = 8**; 255 chirps per channel, +/- 8.1 m/s. Map made by
  RadarBench's default :class:`radarbench.RadarPipeline` (Hann windows, zero-velocity notch).
  Scored: speeds of 4.5 m/s or more, ranges 1.5-26 m, and nothing within 2.5 m of the range of
  the camera-labelled object (frames without a label are skipped). This was fixed before any rate
  was looked at, from the labelled objects (people, a cyclist, a slow car: torso below ~3.5 m/s).
* **Saab 77 GHz scanning FMCW** (KTH/SAAB, see :mod:`radarbench.validation.kth_saab`): one
  channel, so **K = 1**; 256 sweeps at 17 kHz, +/- 16.5 m/s, 5 range cells per segment, so the
  CFAR runs along Doppler only. Scored: walking people only, speeds of 9 m/s or more.

What a "false alarm" here really is
-----------------------------------
A scored cell that crosses the threshold. In the AWR1843 maps the noise floor is not flat across
range: the receiver's anti-alias filter rolls it off near the far edge, leakage lifts it near zero
range, and strong static reflectors lift their own range column at every speed (their phase
noise). A plain CA-CFAR, whose training ring spans 21 range columns, underestimates the noise in
those columns and runs 7x hot at 1e-4 (34x at 1e-6). ``equalise=True`` (:func:`radarbench.cfar.range_floor_gain`)
flattens the floor first; both are reported.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PFAS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
#: AWR1843 sequences used: each holds only slow, labelled people, one cyclist or one slow car.
#: The first three set the method; pms2000 (downloaded afterwards) is an untouched replication.
#: Not used: 2019_05_09_mlms003 (up to 12 objects per frame, label tracks jump by tens of m/s) and
#: 2019_05_29_pbms007 (a motorbike: speed not bounded well enough to clear the scored band).
GAO_SEQUENCES = ("2019_04_09_bms1000", "2019_04_09_cms1000", "2019_04_09_pms1000", "2019_04_09_pms2000")
GAO_REGION = {"v_min": 4.5, "r_min": 1.5, "r_max": 26.0, "object_gap_m": 2.5}
KTH_REGION = {"v_min": 9.0, "labels": ("human_walk",)}


def rate_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) confidence interval of a rate seen as ``k`` events in ``n`` trials."""
    from scipy.stats import beta
    a = 1.0 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def summarise(counts: dict, cells: int) -> list[dict]:
    """Rows ``{pfa, false_alarms, cells, measured, ci95, ratio, ratio_ci95}`` from {pfa: count}."""
    out = []
    for p, k in sorted(counts.items(), reverse=True):
        lo, hi = rate_ci(int(k), int(cells))
        m = k / max(cells, 1)
        out.append({"pfa": p, "false_alarms": int(k), "cells": int(cells), "measured": m, "ci95": (lo, hi),
                    "ratio": m / p, "ratio_ci95": (lo / p, hi / p)})
    return out


def window_power_correlation(w, max_lag: int = 16) -> np.ndarray:
    """Noise power correlation between FFT bins ``l`` apart for window ``w`` (l = 0..max_lag).

    For complex Gaussian noise the amplitude correlation of bins l apart is the normalised
    Fourier transform of ``w**2`` at lag l, and the power correlation is its magnitude squared.
    """
    w2 = np.asarray(w, dtype=float) ** 2
    n = len(w2)
    return np.array([abs(np.sum(w2 * np.exp(-2j * np.pi * lag * np.arange(n) / n))) ** 2 / np.sum(w2) ** 2
                     for lag in range(max_lag + 1)])


def _alphas(method: str, n_ring: int, eff: float, k_int: int, pfas, os_k_frac: float = 0.75) -> dict:
    from radarbench import cfar as C
    ne = C._eff(n_ring, eff)
    if method == "ca":
        return {p: C.alpha_ca(ne, p, k_int) for p in pfas}
    if method == "log":
        return {p: C.alpha_log(ne, p, k_int) for p in pfas}
    if method == "os":
        k = max(1, min(n_ring, int(round(os_k_frac * n_ring))))
        return {p: C._alpha_os_eff(n_ring, k, p, k_int, eff) for p in pfas}
    raise ValueError("method must be 'ca', 'os' or 'log'")


def _gain_factor(alphas: dict, method: str, pfa: float, s2: float, n_ring: int, eff: float, k_int: int) -> float:
    """The factor :func:`radarbench.cfar._equalised` multiplies alpha by (1.0 when ``s2`` is 0)."""
    if s2 <= 0:
        return 1.0
    a = _alphas(method, n_ring, eff, k_int, (pfa / 2, pfa * 2))
    b = math.log(4.0) / math.log(a[pfa / 2] / a[pfa * 2])
    return math.exp(0.5 * b * s2)


# ----------------------------------------------------------------------------- TI AWR1843 raw ADC

def gao_sequences(root=None) -> list[Path]:
    """The :data:`GAO_SEQUENCES` present under ``<root>/gao_rawadc/Automotive/``."""
    from . import raw_adc_awr1843 as G
    return [p for p in G.sequences(root) if p.name in GAO_SEQUENCES]


def read_gao_labels(seq_dir) -> dict[int, list[tuple[float, float]]]:
    """Camera labels per label frame as (px, py) in metres (track and class ids may be written as
    ``167.00`` in some sequences, so every field is read as a number)."""
    out = {}
    for f in Path(seq_dir, "text_labels").glob("*.csv"):
        rows = [ln.split(",") for ln in f.read_text().strip().splitlines() if ln.strip()]
        if rows:
            out[int(f.stem)] = [(float(r[2]), float(r[3])) for r in rows]
    return out


def gao_false_alarms(seq_dirs, methods=("ca", "os", "log"), pfas=PFAS, equalise: bool = True,
                     step: int = 1, max_frames: int | None = None, region: dict | None = None) -> dict:
    """Measured false-alarm rates of 2-D CFAR on real AWR1843 noise (see the module docstring).

    The map is the default pipeline's (8 virtual channels summed, K = 8). Each CFAR uses the
    pipeline's own ring (guard (2, 2), train (4, 8)) and its correction for correlated bins
    (``cell_efficiency``: variance-matched for CA and log, Pfa-matched on simulated noise for OS).
    Returns ``{method: [rows from summarise()]}`` plus ``n_integrated``, ``frames``, ``region``.
    """
    import radarbench as rb
    from radarbench import cfar as C
    from radarbench.pipeline import os_train_efficiency

    from . import raw_adc_awr1843 as G
    reg = dict(GAO_REGION, **(region or {}))
    wf = G.waveform()
    pipe = rb.RadarPipeline(wf, rb.PipelineSettings(max_detections=1))
    s = pipe.settings
    guard, train = tuple(s.cfar_guard), tuple(s.cfar_train)
    k_int = wf.n_rx   # theory: the map sums the 8 virtual channels (2 transmitters x 4 receivers)
    n_ring = len(C.ring_offsets(guard, train))
    eff_ca = pipe._train_efficiency(guard, train)
    effs = {"ca": eff_ca, "log": eff_ca,
            "os": os_train_efficiency(wf, rb.PipelineSettings(cfar_method="os"), pipe.range_window, guard, train)}
    alphas = {m: _alphas(m, n_ring, effs[m], k_int, pfas) for m in methods}
    fns = {"ca": C.ca_cfar_2d, "os": C.os_cfar_2d, "log": C.log_cfar_2d}
    va, ra = pipe.velocity_axis, pipe.range_axis
    base = (np.abs(va)[:, None] >= reg["v_min"]) & (ra >= reg["r_min"])[None, :] & (ra <= reg["r_max"])[None, :]
    notch = pipe._notch
    exclude = None if notch is None else np.repeat(notch[:, None], len(ra), axis=1)
    counts = {m: dict.fromkeys(pfas, 0) for m in methods}
    cells = frames = 0
    for seq in seq_dirs:
        labels = read_gao_labels(seq)
        files = sorted(Path(seq, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[::step][:max_frames]
        for f in files:
            lab = labels.get(int(f.stem) - G.CONVENTIONS["frame_offset"])  # label frame matching this radar frame
            if not lab:
                continue
            score = base.copy()
            for px, py in lab:
                score &= ~(np.abs(ra - math.hypot(px, py)) < reg["object_gap_m"])[None, :]
            power = pipe.process(G.read_frame(f)).power
            # equalise=True raises alpha by exp(b s2 / 2) to allow for the noise of the column gains
            # (see radarbench.cfar._equalised); the same factor is applied here for every pfa, so one
            # CFAR pass per method serves all of them (tests check this against the detector's mask)
            s2 = C.gain_log_variance(power, exclude) if equalise else 0.0
            for m in methods:
                res = fns[m](power, guard, train, pfa=pfas[0], n_integrated=k_int, exclude=exclude,
                             cell_efficiency=effs[m], equalise=equalise)
                z = power[score] / res.noise[score]
                for p in pfas:
                    counts[m][p] += int(np.count_nonzero(z > alphas[m][p] * _gain_factor(alphas[m], m, p, s2,
                                                                                          n_ring, effs[m], k_int)))
            cells += int(score.sum())
            frames += 1
    out = {m: summarise(counts[m], cells) for m in methods}
    out.update({"n_integrated": k_int, "frames": frames, "region": reg, "equalise": equalise})
    return out


# ----------------------------------------------------------------------------- Saab 77 GHz (KTH)

def kth_false_alarms(recordings, methods=("ca", "log"), pfas=PFAS[:4], region: dict | None = None,
                     guard: int = 2, train: int = 8) -> dict:
    """Measured false-alarm rates of Doppler-only CFAR on real single-channel Saab noise.

    ``recordings`` from :func:`radarbench.validation.kth_saab.load`. Each segment (5 range cells x
    256 sweeps) becomes a (Doppler, range) power map with a Hann window over the sweeps; the CFAR
    trains along Doppler only (``train`` cells each side, as the pipeline does for maps without a
    range axis), K = 1 (one channel), and its ``cell_efficiency`` comes from the Hann window's
    bin-to-bin correlation (:func:`window_power_correlation`). OS is left out: its correlation
    correction needs the pipeline's calibration, which does not apply to this hand-built map.
    """
    from radarbench import cfar as C

    from . import kth_saab as KS
    reg = dict(KTH_REGION, **(region or {}))
    w = np.hanning(KS.N_SWEEPS)
    off = C.ring_offsets((guard, 0), (train, 0))
    eff = C.effective_cells(off, window_power_correlation(w), None) / len(off)
    alphas = {m: _alphas(m, len(off), eff, 1, pfas) for m in methods}
    fns = {"ca": C.ca_cfar_2d, "log": C.log_cfar_2d}
    v = (np.arange(KS.N_SWEEPS) - KS.N_SWEEPS // 2) / (KS.N_SWEEPS // 2) * KS.WAVELENGTH / (4 * KS.PRI)
    rows = np.abs(v) >= reg["v_min"]
    counts = {m: dict.fromkeys(pfas, 0) for m in methods}
    cells = segs = 0
    for rec in recordings:
        if rec["label"] not in reg["labels"]:
            continue
        x = np.asarray(rec["data"]).reshape(-1, KS.N_CELLS, KS.N_SWEEPS)
        spec = np.abs(np.fft.fftshift(np.fft.fft(x * w, axis=-1), axes=-1)) ** 2
        for seg in spec:
            power = seg.T  # (Doppler, range cell)
            for m in methods:
                res = fns[m](power, (guard, 0), (train, 0), pfa=pfas[0], n_integrated=1,
                             wrap=(True, False), cell_efficiency=eff)
                z = power[rows] / res.noise[rows]
                for p in pfas:
                    counts[m][p] += int(np.count_nonzero(z > alphas[m][p]))
            cells += int(rows.sum()) * power.shape[1]
            segs += 1
    out = {m: summarise(counts[m], cells) for m in methods}
    out.update({"n_integrated": 1, "segments": segs, "region": reg, "cell_efficiency": eff})
    return out


def format_table(name: str, result: dict, methods) -> str:
    """Plain-text table of a result from :func:`gao_false_alarms` / :func:`kth_false_alarms`."""
    lines = [f"{name}: K = {result['n_integrated']}"]
    for m in methods:
        for r in result[m]:
            lo, hi = r["ratio_ci95"]
            lines.append(f"  {m:3s} pfa={r['pfa']:.0e} cells={r['cells']:>10d} hits={r['false_alarms']:>7d} "
                         f"rate={r['measured']:.2e} ratio={r['ratio']:.2f} (95% {lo:.2f}-{hi:.2f})")
    return "\n".join(lines)
