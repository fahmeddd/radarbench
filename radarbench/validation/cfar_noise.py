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
the scene. Every rate comes with a Clopper-Pearson (exact binomial) 95 % confidence interval, and K is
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

A second weakness, found in December 2026: the columns of strong static reflectors hold noise that
the 8 channels share in part (or that sits mostly in one receiver), so it behaves like fewer than 8
looks: nine such columns (9 % of the cells) held 562 of the 2,979 CA false alarms at 1e-4 and ran
6x hot at 1e-6 (:func:`column_share`).
``looks="measured"`` measures each column's looks from the channels
(:func:`radarbench.cfar.effective_looks`) and raises the threshold only where they are clearly
below 8.

Confidence intervals
--------------------
Two are given. The Clopper-Pearson (exact binomial) interval treats every cell as independent; it is too
narrow when false alarms bunch (a bad frame, a bad column). The **block bootstrap** resamples whole
units (1-second blocks of 30 frames for the AWR1843, whole recordings for KTH/SAAB, whole takes
for Glasgow) and is the one the stable bar uses; the larger upper limit of the two is quoted.

The Glasgow 5.8 GHz radar (tried as a second radar, December 2026)
------------------------------------------------------------------
One receiver (K = 1), 1000 chirps per second, maps of 128 chirps (+/- 12.4 m/s), people moving
limbs at no more than ~5 m/s. Noise-only rule fixed before any rate was looked at: speeds of
8 m/s or more, range bins 10-117 (the CFAR ring stays off the ends of the range axis), nothing
else excluded. Subsets 1-6 to set the method, subset 7 kept untouched. It fails as a noise
source: about half the takes carry narrow Doppler lines (multiples of ~125 Hz, a few dB above the
floor) at fixed ranges, persistent signals rather than noise, and CFAR rightly flags them
(:func:`glasgow_doppler_line_db`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PFAS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
#: AWR1843 sequences used: each holds only slow, labelled people, one cyclist or one slow car.
#: The first three set the method; pms2000 (downloaded afterwards) was kept untouched for the CFAR rates
#: (the close-objects angle work, validation.two_target_angle, had already used it).
#: Not used: 2019_05_09_mlms003 (up to 12 objects per frame, label tracks jump by tens of m/s) and
#: 2019_05_29_pbms007 (a motorbike: speed not bounded well enough to clear the scored band).
GAO_SEQUENCES = ("2019_04_09_bms1000", "2019_04_09_cms1000", "2019_04_09_pms1000", "2019_04_09_pms2000")
#: More recordings of the same release, chosen from their labels only (at most 2 labelled objects per
#: frame, every label track slower than 4.5 m/s radially) before any of their radar data was read,
#: and kept untouched for the CFAR rates: with pms2000 they form the final exam. Read from
#: ``<root>/gao_exam/Automotive/`` (or ``gao_rawadc/Automotive/``). Scored once (December 2026); it
#: failed, mostly because pcms005's approaching car leaks past the range gap into the scored cells.
GAO_EXAM_SEQUENCES = (
    "2019_04_09_pms2000",
    "2019_04_09_css1000",
    "2019_04_30_pbms002",
    "2019_04_30_pbss000",
    "2019_05_29_pcms005",
)
#: Second final exam (round 2, December 2026): every recording of the release whose radar data had never entered a
#: CFAR rate, with at least 600 labelled frames, chosen from labels only before any of their radar data was read.
#: Read from ``<root>/gao_exam2/Automotive/`` (frames re-saved as compressed MAT files) or ``gao_rawadc/Automotive/``.
GAO_EXAM2_SEQUENCES = (
    "2019_04_09_pms3000",
    "2019_04_30_mlms000",
    "2019_04_30_mlms001",
    "2019_04_30_pcms001",
    "2019_05_09_bm1s007",
    "2019_05_09_cm1s003",
    "2019_05_09_mlms003",
    "2019_05_09_pbms004",
    "2019_05_09_pcms002",
    "2019_05_29_bcms000",
    "2019_05_29_mlms006",
    "2019_05_29_pbms007",
)
#: Third final exam (round 3, December 2026): the only two recordings of the release (22 in all) whose radar data had
#: never entered a CFAR rate, chosen by that rule before any of their radar data was read. A car in every labelled
#: frame and only 88 + 137 labelled frames: 0.58 million scored cells (0.70 million from the
#: labels alone), too few to test 1e-6 (even zero alarms
#: would leave an upper 95 % limit of 5.3x); it can test 1e-4. Read from ``<root>/gao_exam3/Automotive/`` (only the
#: labelled frames, re-saved as compressed MAT files).
GAO_EXAM3_SEQUENCES = ("2019_04_30_cm1s000", "2019_05_29_cm1s014")
#: Round 2 tuning set: the first tuning recordings plus the burned first exam.
GAO_TUNING2_SEQUENCES = GAO_SEQUENCES[:3] + GAO_EXAM_SEQUENCES
#: Round-3 method: channels balanced in the flagged columns and in this many columns either side of each
#: (:func:`radarbench.cfar.balance_channels`, ``neighbours=``): a Hann range window's main lobe.
GAO_BALANCE_NEIGHBOURS = 2
GAO_REGION = {"v_min": 4.5, "r_min": 1.5, "r_max": 26.0, "object_gap_m": 2.5}
GAO_BLOCK_FRAMES = 30  # bootstrap unit: 1 s of frames
#: Noise-only rule v2 ("reach guard", December 2026, after the first final exam failed on an approaching
#: car): every cell a labelled or detected object could put echo energy into is left out, see
#: :func:`reach_excluded`. Parameters fixed before any rate was computed with them.
GAO_REGION_V2 = dict(
    GAO_REGION,
    rule="reach",
    speed_factor=3.0,
    speed_margin=0.5,
    half_length={0: 0.5},
    default_half_length=2.5,
    label_frames=(5, 2),
    assoc_m=3.0,
    mover_v_low=2.0,
)
GLASGOW_REGION = {"v_min": 8.0, "range_bins": (10, 118)}
GLASGOW_TUNING_SUBSETS = (1, 2, 3, 4, 5, 6)
GLASGOW_EXAM_SUBSET = 7
KTH_REGION = {"v_min": 9.0, "labels": ("human_walk",)}


def rate_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson (exact binomial) confidence interval of a rate seen as ``k`` events in ``n`` trials."""
    from scipy.stats import beta

    a = 1.0 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def block_bootstrap_ratio_ci(
    unit_hits, unit_cells, pfa: float, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval of measured rate / ``pfa``, resampling whole units.

    ``unit_hits[i]`` false alarms in ``unit_cells[i]`` cells of unit i (a block of frames, a
    recording, a take). Resampling units, not cells, keeps whatever makes false alarms bunch
    (a bad frame, a bad column) inside each draw, so the interval is honest when they do.
    """
    h = np.asarray(unit_hits, dtype=float)
    c = np.asarray(unit_cells, dtype=float)
    if len(h) < 2 or c.sum() <= 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(h), size=(n_boot, len(h)))
    r = h[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1.0) / pfa
    a = (1.0 - level) / 2
    return float(np.quantile(r, a)), float(np.quantile(r, 1 - a))


def summarise(counts: dict, cells: int, unit_hits: dict | None = None, unit_cells=None) -> list[dict]:
    """Rows ``{pfa, false_alarms, cells, expected, measured, ci95, ratio, ratio_ci95, ...}`` from {pfa: count}.

    ``ratio_ci95`` is Clopper-Pearson (exact binomial, cells independent). With per-unit counts
    (``unit_hits`` {pfa: [hits per unit]}, ``unit_cells`` [cells per unit]) the rows also hold
    ``units``, ``ratio_ci95_boot`` (:func:`block_bootstrap_ratio_ci`) and ``ratio_upper``, the
    larger of the two upper limits (what the stable bar is checked against).
    """
    out = []
    for p, k in sorted(counts.items(), reverse=True):
        lo, hi = rate_ci(int(k), int(cells))
        m = k / max(cells, 1)
        row = {
            "pfa": p,
            "false_alarms": int(k),
            "cells": int(cells),
            "expected": float(cells) * p,
            "measured": m,
            "ci95": (lo, hi),
            "ratio": m / p,
            "ratio_ci95": (lo / p, hi / p),
            "ratio_upper": hi / p,
        }
        if unit_hits is not None:
            blo, bhi = block_bootstrap_ratio_ci(unit_hits[p], unit_cells, p)
            row.update(
                {
                    "units": len(unit_cells),
                    "ratio_ci95_boot": (blo, bhi),
                    "ratio_upper": max(hi / p, bhi) if np.isfinite(bhi) else hi / p,
                }
            )
        out.append(row)
    return out


def window_power_correlation(w, max_lag: int = 16) -> np.ndarray:
    """Noise power correlation between FFT bins ``l`` apart for window ``w`` (l = 0..max_lag).

    For complex Gaussian noise the amplitude correlation of bins l apart is the normalised
    Fourier transform of ``w**2`` at lag l, and the power correlation is its magnitude squared.
    """
    w2 = np.asarray(w, dtype=float) ** 2
    n = len(w2)
    return np.array(
        [
            abs(np.sum(w2 * np.exp(-2j * np.pi * lag * np.arange(n) / n))) ** 2 / np.sum(w2) ** 2
            for lag in range(max_lag + 1)
        ]
    )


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


def gao_exam_sequences(root=None) -> list[Path]:
    """The :data:`GAO_EXAM_SEQUENCES` present under ``<root>/gao_rawadc/Automotive/`` or ``<root>/gao_exam/Automotive/``."""
    import os

    from . import raw_adc_awr1843 as G

    root = root if root is not None else os.environ.get("RADARBENCH_DATA_DIR")
    found = {p.name: p for p in G.sequences(root) if p.name in GAO_EXAM_SEQUENCES}
    if root:
        extra = Path(root) / "gao_exam" / "Automotive"
        if extra.is_dir():
            for p in sorted(extra.iterdir()):
                if p.name in GAO_EXAM_SEQUENCES and (p / "radar_raw_frame").is_dir():
                    found.setdefault(p.name, p)
    return [found[n] for n in GAO_EXAM_SEQUENCES if n in found]


def _find_sequences(names, extra_dirs, root=None) -> list[Path]:
    import os

    from . import raw_adc_awr1843 as G

    root = root if root is not None else os.environ.get("RADARBENCH_DATA_DIR")
    found = {p.name: p for p in G.sequences(root) if p.name in names}
    if root:
        for d in extra_dirs:
            extra = Path(root) / d / "Automotive"
            if extra.is_dir():
                for p in sorted(extra.iterdir()):
                    if p.name in names and (p / "radar_raw_frame").is_dir():
                        found.setdefault(p.name, p)
    return [found[n] for n in names if n in found]


def gao_tuning2_sequences(root=None) -> list[Path]:
    """The round-2 tuning recordings (:data:`GAO_TUNING2_SEQUENCES`) that are present."""
    return _find_sequences(GAO_TUNING2_SEQUENCES, ("gao_exam",), root)


def gao_exam2_sequences(root=None) -> list[Path]:
    """The second final exam's recordings (:data:`GAO_EXAM2_SEQUENCES`) that are present."""
    return _find_sequences(GAO_EXAM2_SEQUENCES, ("gao_exam2",), root)


def gao_exam3_sequences(root=None) -> list[Path]:
    """The third final exam's recordings (:data:`GAO_EXAM3_SEQUENCES`) that are present."""
    return _find_sequences(GAO_EXAM3_SEQUENCES, ("gao_exam3",), root)


def _gao_setup():
    """Pipeline, ring, K, per-method cell efficiencies and the Doppler correlation of the default chain."""
    import radarbench as rb
    from radarbench import cfar as C
    from radarbench.pipeline import noise_correlation, os_train_efficiency

    from . import raw_adc_awr1843 as G

    wf = G.waveform()
    pipe = rb.RadarPipeline(wf, rb.PipelineSettings(max_detections=1))
    s = pipe.settings
    guard, train = tuple(s.cfar_guard), tuple(s.cfar_train)
    eff_ca = pipe._train_efficiency(guard, train)
    effs = {
        "ca": eff_ca,
        "log": eff_ca,
        "os": os_train_efficiency(wf, rb.PipelineSettings(cfar_method="os"), pipe.range_window, guard, train),
    }
    rho_d, _rho_r = noise_correlation(wf, s, pipe.range_window, 8, pipe._invalid)  # Doppler bins' power correlation
    return pipe, guard, train, wf.n_rx, len(C.ring_offsets(guard, train)), effs, rho_d


def label_speeds(labels: dict, frames=(5, 2), assoc_m: float = 3.0, fps: float = 30.0) -> dict:
    """Ground speed (m/s) of every labelled object, from its label positions over time.

    For object i in frame f: the nearest label of the same class within ``assoc_m`` in frames
    f +- frames[0] and f +- frames[1]; the largest displacement rate found (label jitter can only
    make it larger, which makes the guard more cautious). NaN where no partner is found (then the
    object counts as able to reach every speed). Track ids are not used: in this release they
    are not reliable from frame to frame.
    """
    out = {}
    for f, objs in labels.items():
        sp = []
        for _tid, c, px, py in objs:
            best = None
            for g in (f - frames[0], f + frames[0], f - frames[1], f + frames[1]):
                o = labels.get(g)
                if not o:
                    continue
                d = [math.hypot(px - qx, py - qy) for _t, cc, qx, qy in o if cc == c]
                if d and min(d) <= assoc_m:
                    v = min(d) * fps / abs(g - f)
                    best = v if best is None else max(best, v)
            sp.append(float("nan") if best is None else best)
        out[f] = sp
    return out


def reach_excluded(objects, va, ra, reg: dict) -> np.ndarray:
    """Cells (Doppler, range) that the given objects could put echo energy into (rule v2).

    ``objects``: (range m, ground speed m/s, half length m) each. From first principles: an object
    moving at ground speed s has no part moving faster than about 3 s (a swinging foot, the top of
    a wheel), so its echoes, multipath ones included, stay within radial speeds |v| <= u = 3 s +
    0.5 m/s, folded by Doppler aliasing (u beyond the unambiguous speed reaches every speed). Its
    nearest echo comes from its nearest part, r - half length, less the usual 2.5 m gap; a path
    reflected via the object is longer, never shorter, so nothing it causes appears closer. The
    region beyond that range, at the reachable speeds, is excluded; so is the +-2.5 m gap.
    """
    va = np.asarray(va, float)
    ra = np.asarray(ra, float)
    v_unamb = float(np.max(np.abs(va))) + 0.5 * float(np.median(np.diff(np.sort(va))))
    ex = np.zeros((len(va), len(ra)), bool)
    for r, s, hl in objects:
        ex |= (np.abs(ra - r) < reg["object_gap_m"])[None, :]
        u = np.inf if not np.isfinite(s) else reg["speed_factor"] * s + reg["speed_margin"]
        speeds = np.ones(len(va), bool) if u >= v_unamb else np.abs(va) <= u
        ex |= speeds[:, None] & (ra >= r - hl - reg["object_gap_m"])[None, :]
    return ex


def label_only_cells(seq_dir, reg: dict | None = None) -> dict:
    """Noise-only cells of one recording under rule v1 (+-2.5 m gap) and rule v2 (labelled objects' reach
    only, before the radar's own mover checks), from its labels alone: what the rules cost, known before
    any radar data is read."""
    from . import raw_adc_awr1843 as G

    reg = dict(GAO_REGION_V2, **(reg or {}))
    pipe = _gao_setup()[0]
    va, ra = pipe.velocity_axis, pipe.range_axis
    base = (np.abs(va)[:, None] >= reg["v_min"]) & (ra >= reg["r_min"])[None, :] & (ra <= reg["r_max"])[None, :]
    labels = G.read_labels(seq_dir)
    speeds = label_speeds(labels, reg["label_frames"], reg["assoc_m"])
    v1 = v2 = 0
    for f, lab in labels.items():
        gap = np.zeros(len(ra), bool)
        for _t, _c, px, py in lab:
            gap |= np.abs(ra - math.hypot(px, py)) < reg["object_gap_m"]
        v1 += int((base & ~gap[None, :]).sum())
        objs = [
            (math.hypot(px, py), sp, reg["half_length"].get(c, reg["default_half_length"]))
            for (_t, c, px, py), sp in zip(lab, speeds[f])
        ]
        v2 += int((base & ~reach_excluded(objs, va, ra, reg)).sum())
    return {"frames": len(labels), "rule_v1": v1, "rule_v2": v2}


def _default_flags(power, pipe, exclude, effs, v_low: float) -> np.ndarray:
    """(range m, velocity m/s) of every cell the default CFAR (equalised CA, 1e-6) flags at |v| >= ``v_low``."""
    from radarbench import cfar as C

    va, ra = pipe.velocity_axis, pipe.range_axis
    s = pipe.settings
    res = C.ca_cfar_2d(
        power,
        tuple(s.cfar_guard),
        tuple(s.cfar_train),
        pfa=1e-6,
        n_integrated=8,
        exclude=exclude,
        cell_efficiency=effs["ca"],
        equalise=True,
    )
    hit = res.mask & (np.abs(va) >= v_low)[:, None]
    if exclude is not None:
        hit &= ~exclude
    d, r = np.nonzero(hit)
    return np.column_stack([ra[r], va[d]]) if len(d) else np.zeros((0, 2))


def _guard_band_movers(flags, label_ranges, reg) -> list:
    """Unlabelled movers seen by the radar itself just below the scored band: flags at ``mover_v_low`` <=
    |v| < v_min further than the gap from every label; one object (unknown class) per flagged range."""
    out = {}
    for r, v in flags:
        if abs(v) >= reg["v_min"] or any(abs(r - lr) < reg["object_gap_m"] for lr in label_ranges):
            continue
        out[r] = max(out.get(r, 0.0), abs(v))
    return [(r, s, reg["default_half_length"]) for r, s in out.items()]


def _persistent_movers(
    cur, prev, nxt, fps: float = 30.0, tol_r: float = 0.5, tol_v: float = 0.5, half_length: float = 2.5
) -> list:
    """Flags of this frame that a flag in the previous or next frame of the same recording confirms: within
    ``tol_r`` of r + v dt (either sign convention) and ``tol_v`` of v. Thermal false alarms do not move
    consistently from frame to frame; real objects do. Each confirmed flag becomes an object of unknown
    class with ground speed |v|."""
    out = []
    f = cur["flags"]
    if len(f) == 0:
        return out
    for other in (prev, nxt):
        if other is None or other["fid"][0] != cur["fid"][0] or abs(other["fid"][1] - cur["fid"][1]) != 1:
            continue
        g = other["flags"]
        if len(g) == 0:
            continue
        dt = (other["fid"][1] - cur["fid"][1]) / fps
        for r, v in f:
            dv = np.abs(g[:, 1] - v) <= tol_v
            dr = np.minimum(np.abs(g[:, 0] - (r + v * dt)), np.abs(g[:, 0] - (r - v * dt))) <= tol_r
            if np.any(dv & dr):
                out.append((float(r), abs(float(v)), half_length))
    return out


def gao_false_alarms(
    seq_dirs,
    methods=("ca", "os", "log"),
    pfas=PFAS,
    equalise: bool = True,
    step: int = 1,
    max_frames: int | None = None,
    region: dict | None = None,
    looks: str = "channels",
    block: int = GAO_BLOCK_FRAMES,
    signal_gate: float | None = None,
    balance_neighbours: int = 0,
) -> dict:
    """Measured false-alarm rates of 2-D CFAR on real AWR1843 noise (see the module docstring).

    The map is the default pipeline's (8 virtual channels summed, K = 8). Each CFAR uses the
    pipeline's own ring (guard (2, 2), train (4, 8)) and its correction for correlated bins
    (``cell_efficiency``: variance-matched for CA and log, Pfa-matched on simulated noise for OS).
    ``looks="measured"`` passes each frame's :func:`radarbench.cfar.effective_looks` (from the
    channels, the pipeline's Doppler correlation) to the detector; ``"channels"`` uses K = 8
    everywhere. Returns ``{method: [rows from summarise()]}`` plus ``n_integrated``, ``frames``,
    ``region``, ``looks`` and ``columns_adjusted`` (share of frame-columns given fewer looks).
    Bootstrap units: blocks of ``block`` consecutive frames of one recording. ``balance_neighbours``
    (with ``looks="balanced"``) also balances that many columns either side of each flagged column
    (:func:`radarbench.cfar.balance_channels`, round 3).
    """
    from . import raw_adc_awr1843 as G

    reg = dict(GAO_REGION, **(region or {}))
    reach = reg.get("rule") == "reach"

    def source(pipe):
        va, ra = pipe.velocity_axis, pipe.range_axis
        base = (np.abs(va)[:, None] >= reg["v_min"]) & (ra >= reg["r_min"])[None, :] & (ra <= reg["r_max"])[None, :]
        for seq in seq_dirs:
            labels = G.read_labels(seq)
            speeds = label_speeds(labels, reg["label_frames"], reg["assoc_m"]) if reach else None
            all_files = sorted(Path(seq, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))
            for fi in list(range(len(all_files)))[::step][:max_frames]:
                f = all_files[fi]
                key = int(f.stem) - G.CONVENTIONS["frame_offset"]  # label frame matching this radar frame
                lab = labels.get(key)
                if not lab:
                    continue
                score = base.copy()
                if reach:
                    objs = [
                        (math.hypot(px, py), sp, reg["half_length"].get(c, reg["default_half_length"]))
                        for (_t, c, px, py), sp in zip(lab, speeds[key])
                    ]
                    score &= ~reach_excluded(objs, va, ra, reg)
                    yield (seq.name, fi // block), G.read_frame(f), score, [o[0] for o in objs], (seq.name, int(f.stem))
                else:
                    for _tid, _cls, px, py in lab:
                        score &= ~(np.abs(ra - math.hypot(px, py)) < reg["object_gap_m"])[None, :]
                    yield (seq.name, fi // block), G.read_frame(f), score, None, (seq.name, int(f.stem))

    out = _gao_count(source, methods, pfas, equalise, looks, reg if reach else None, signal_gate, balance_neighbours)
    out.update({"region": reg, "block_frames": block})
    return out


def gao_simulated_false_alarms(
    n_frames: int,
    methods=("ca", "os", "log"),
    pfas=PFAS,
    equalise: bool = True,
    looks: str = "channels",
    seed: int = 0,
    block: int = GAO_BLOCK_FRAMES,
    reach: bool = False,
    balance_neighbours: int = 0,
) -> dict:
    """The same count on simulated receiver noise: complex white Gaussian noise in the AWR1843 raw
    layout (4 receivers x 510 chirps x 128 samples) through the same default pipeline, scored in the
    same speed and range region. Here the noise really is Gamma(8) in every cell, so every ratio
    should be 1 within its interval, with or without measured looks. ``reach=True`` also runs the
    radar-based parts of rule v2 (guard-band and persistent movers), which on pure noise should
    remove almost nothing."""
    rng = np.random.default_rng(seed)

    def source(pipe):
        va, ra = pipe.velocity_axis, pipe.range_axis
        reg = GAO_REGION
        score = (np.abs(va)[:, None] >= reg["v_min"]) & (ra >= reg["r_min"])[None, :] & (ra <= reg["r_max"])[None, :]
        for i in range(n_frames):
            raw = (rng.standard_normal((4, 510, 128)) + 1j * rng.standard_normal((4, 510, 128))) / np.sqrt(2)
            yield ("sim", i // block), raw, score, None, ("sim", i)

    out = _gao_count(
        source, methods, pfas, equalise, looks, GAO_REGION_V2 if reach else None, balance_neighbours=balance_neighbours
    )
    out["cells_offered"] = n_frames * int(score_cells_per_frame())
    return out


def score_cells_per_frame() -> int:
    """Cells per frame in :data:`GAO_REGION` before any object is excluded (the default pipeline's axes)."""
    pipe = _gao_setup()[0]
    va, ra = pipe.velocity_axis, pipe.range_axis
    reg = GAO_REGION
    return int(
        ((np.abs(va)[:, None] >= reg["v_min"]) & (ra >= reg["r_min"])[None, :] & (ra <= reg["r_max"])[None, :]).sum()
    )


def _gao_count(
    source,
    methods,
    pfas,
    equalise: bool,
    looks: str,
    reach_reg: dict | None = None,
    signal_gate: float | None = None,
    balance_neighbours: int = 0,
) -> dict:
    """Count false alarms over the frames ``source(pipe)`` yields as (unit, raw frame, scored-cell mask,
    label ranges, frame id). With ``reach_reg`` (rule v2) the radar's own detections of unlabelled movers
    also remove their reachable cells: flags just below the scored band (:func:`_guard_band_movers`) and
    flags that move consistently between neighbouring frames (:func:`_persistent_movers`).

    Those flags come from one fixed detector (equalised CA at 1e-6 with 8 looks) run on the un-balanced
    map, so every method and every ``looks`` setting is scored on the same cells. They are still the
    radar's own alarms, so the cells they remove are not independent of what is being measured: the
    result also reports ``radar_removed`` (cells and alarms in them) and ``labels_only`` (the rows for
    rule v2 from the labels alone, kept + removed cells), a bound that does not depend on the radar."""
    from radarbench import cfar as C

    if looks not in ("channels", "measured", "balanced"):
        raise ValueError("looks must be 'channels', 'measured' or 'balanced'")
    pipe, guard, train, k_int, n_ring, all_effs, rho_d = _gao_setup()
    effs = {m: all_effs[m] for m in methods}
    alphas = {m: _alphas(m, n_ring, effs[m], k_int, pfas) for m in methods}
    fns = {"ca": C.ca_cfar_2d, "os": C.os_cfar_2d, "log": C.log_cfar_2d}
    notch = pipe._notch
    exclude = None if notch is None else np.repeat(notch[:, None], len(pipe.range_axis), axis=1)
    counts = {m: dict.fromkeys(pfas, 0) for m in methods}
    by_col = {m: {p: np.zeros(len(pipe.range_axis), int) for p in pfas} for m in methods}
    cells_by_col = np.zeros(len(pipe.range_axis), int)
    units: dict = {}
    cells = frames = adj = cols = cells_removed = 0
    counts_removed = {m: dict.fromkeys(pfas, 0) for m in methods}
    movers = persistent = 0
    va, ra = pipe.velocity_axis, pipe.range_axis

    def prepared():
        for unit, raw, score, label_ranges, fid in source(pipe):
            fr = pipe.process(raw)
            power = fr.power
            cube = fr.rd_cube
            if looks == "balanced":  # balance the channels in the columns with too few looks, then measure again
                lk0 = C.effective_looks(cube, exclude, k_int, rho_doppler=rho_d, signal_gate=signal_gate)
                if np.any(lk0 < k_int):
                    cube = C.balance_channels(cube, lk0[0] < k_int, exclude, neighbours=balance_neighbours)
                    power = (cube.real**2 + cube.imag**2).sum(axis=0)
            rec = {
                "unit": unit,
                "score": score,
                "power": power,
                "cube": cube,
                "fid": fid,
                "label_ranges": label_ranges or [],
            }
            if reach_reg is not None:  # one fixed detector on the un-balanced map, so every method sees the same cells
                rec["flags"] = _default_flags(fr.power, pipe, exclude, all_effs, reach_reg["mover_v_low"])
            yield rec

    def score_frame(rec):
        nonlocal cells, frames, adj, cols, cells_removed
        power, cube, score = rec["power"], rec["cube"], rec["score"]
        removed = rec.get("removed", np.zeros_like(score))
        full = score | removed  # rule v2 from the labels alone
        rm = removed[full]  # which of the full cells the radar's own checks removed
        lk = None
        if looks in ("measured", "balanced"):
            lk = C.effective_looks(cube, exclude, k_int, rho_doppler=rho_d, signal_gate=signal_gate)
            adj += int((lk < k_int).sum())
            cols += lk.size
        # equalise=True raises alpha by exp(b s2 / 2) to allow for the noise of the column gains
        # (see radarbench.cfar._equalised); the same factor is applied here for every pfa, so one
        # CFAR pass per method serves all of them (tests check this against the detector's mask)
        s2 = C.gain_log_variance(power, exclude) if equalise else 0.0
        u = units.setdefault(
            rec["unit"],
            {
                "cells": 0,
                "cells_lo": 0,
                **{m: dict.fromkeys(pfas, 0) for m in methods},
                **{("lo", m): dict.fromkeys(pfas, 0) for m in methods},
            },
        )
        cidx_full = np.nonzero(full)[1]
        cidx = cidx_full[~rm]
        for m in methods:
            res = fns[m](
                power,
                guard,
                train,
                pfa=pfas[0],
                n_integrated=k_int,
                exclude=exclude,
                cell_efficiency=effs[m],
                equalise=equalise,
            )
            z = power[full] / res.noise[full]
            for p in pfas:
                thr = alphas[m][p] * _gain_factor(alphas[m], m, p, s2, n_ring, effs[m], k_int)
                if lk is not None:
                    thr = thr * C._looks_factor(m, n_ring, effs[m], p, k_int, lk)[0, cidx_full]
                hit_full = z > thr
                hit = hit_full[~rm]
                k = int(np.count_nonzero(hit))
                k_rm = int(np.count_nonzero(hit_full[rm]))
                counts[m][p] += k
                counts_removed[m][p] += k_rm
                u[m][p] += k
                u[("lo", m)][p] += k + k_rm
                by_col[m][p] += np.bincount(cidx[hit], minlength=len(by_col[m][p]))
        cells_by_col[:] += score.sum(axis=0)
        n = int(score.sum())
        cells += n
        cells_removed += int(rm.sum())
        u["cells"] += n
        u["cells_lo"] += n + int(rm.sum())
        frames += 1

    it = prepared()
    prev, cur = None, next(it, None)
    while cur is not None:
        nxt = next(it, None)
        if reach_reg is not None:
            mv = _guard_band_movers(cur["flags"], cur["label_ranges"], reach_reg)
            pm = _persistent_movers(cur, prev, nxt)
            movers += len(mv)
            persistent += len(pm)
            if mv or pm:
                radar = reach_excluded(mv + pm, va, ra, reach_reg)
                cur["removed"] = cur["score"] & radar
                cur["score"] = cur["score"] & ~radar
        score_frame(cur)
        prev, cur = cur, nxt
    uc = [u["cells"] for u in units.values()]
    out = {m: summarise(counts[m], cells, {p: [u[m][p] for u in units.values()] for p in pfas}, uc) for m in methods}
    uc_lo = [u["cells_lo"] for u in units.values()]
    lo = {
        m: summarise(
            {p: counts[m][p] + counts_removed[m][p] for p in pfas},
            cells + cells_removed,
            {p: [u[("lo", m)][p] for u in units.values()] for p in pfas},
            uc_lo,
        )
        for m in methods
    }
    out["radar_removed"] = {"cells": cells_removed, "hits": {m: dict(counts_removed[m]) for m in methods}}
    out["labels_only"] = lo
    out.update(
        {
            "n_integrated": k_int,
            "frames": frames,
            "equalise": equalise,
            "looks": looks,
            "columns_adjusted": adj / cols if cols else 0.0,
            "detected_movers": movers,
            "persistent_movers": persistent,
            "hits_by_column": {m: {p: v.tolist() for p, v in d.items()} for m, d in by_col.items()},
            "units": {f"{k[0]}:{k[1]}": {"cells": u["cells"], **{m: u[m] for m in methods}} for k, u in units.items()},
            "radar_checks": "fixed detector (equalised CA, 1e-6, 8 looks) on the un-balanced map"
            if reach_reg
            else None,
            "cells_by_column": cells_by_col.tolist(),
        }
    )
    return out


#: Range columns of the strong static reflectors in the three method recordings (5.1-5.8 m and
#: 17.6-18.5 m): their noise has fewer looks than 8 (see :func:`radarbench.cfar.effective_looks`).
GAO_REFLECTOR_COLUMNS = (23, 24, 25, 26, 79, 80, 81, 82, 83)


def reflector_column_diagnosis(seq_dirs, columns=(24, 25, 81, 82), control=(40, 60, 100, 110), step: int = 15) -> dict:
    """What makes the strong reflectors' columns run hot: their fast-speed noise, channel by channel.

    For every ``step``-th frame and each column: the 8 virtual channels' noise power (relative to their
    mean), the 8 x 8 noise covariance of the scored speed rows, its largest eigenvalue over the mean
    one, how much of that top eigenvector sits on a single channel (``top_on_one_channel``: 1/8 if
    spread evenly, 1 if one channel), and how well it lines up with the reflector's own channel
    vector at zero speed (``align_with_reflector``; ~1 for phase noise or leakage of the reflector,
    which every channel sees through the same steering phases). Returns per-group percentiles
    (10, 50, 90) and the median per-channel power in dB.
    """
    import radarbench as rb

    from . import raw_adc_awr1843 as G

    pipe = _gao_setup()[0]
    raw_pipe = rb.RadarPipeline(
        G.waveform(), rb.PipelineSettings(max_detections=1, static_clutter_removal=False, clutter="none")
    )
    fast = np.abs(pipe.velocity_axis) >= GAO_REGION["v_min"]
    zero = int(np.argmin(np.abs(raw_pipe.velocity_axis)))
    acc = {
        k: {"chan": [], "top_eig_over_mean": [], "top_on_one_channel": [], "align_with_reflector": [], "looks": []}
        for k in ("reflector", "control")
    }
    for seq in seq_dirs:
        for f in sorted(Path(seq, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[::step]:
            raw = G.read_frame(f)
            cube = pipe.process(raw).rd_cube
            z0 = raw_pipe.process(raw).rd_cube[:, zero, :]
            for k, cc in (("reflector", columns), ("control", control)):
                for c in cc:
                    x = cube[:, fast, c]
                    R = x @ x.conj().T / x.shape[1]
                    p = np.real(np.diag(R))
                    w, V = np.linalg.eigh(R)
                    e1 = V[:, -1]
                    a = z0[:, c] / np.linalg.norm(z0[:, c])
                    acc[k]["chan"].append(p / p.mean())
                    acc[k]["top_eig_over_mean"].append(w[-1] / w.mean())
                    acc[k]["top_on_one_channel"].append(float(np.max(np.abs(e1) ** 2)))
                    acc[k]["align_with_reflector"].append(float(abs(np.vdot(a, e1)) ** 2))
                    acc[k]["looks"].append(float(w.sum() ** 2 / (w**2).sum()))
    out = {}
    for k, d in acc.items():
        out[k] = {q: np.percentile(v, [10, 50, 90]).round(3).tolist() for q, v in d.items() if q != "chan"}
        out[k]["channel_power_db"] = np.round(10 * np.log10(np.median(np.array(d["chan"]), axis=0)), 2).tolist()
        out[k]["share_with_a_channel_over_1p5db"] = round(float(np.mean(np.array(d["chan"]).max(axis=1) > 10**0.15)), 3)
    return out


def long_term_level(seq_dir, balance_neighbours: int = 0, step: int = 1) -> np.ndarray:
    """Each cell's long-term level relative to its CFAR training ring, over one whole recording (round 3).

    For every ``step``-th frame: the balanced map (as ``looks="balanced"``) divided by equalised CA's own
    noise estimate, i.e. the CFAR test statistic, averaged over frames and divided by its mean over the
    scored speed band. On noise that is the same everywhere every cell reads 1.00 +- ~0.012 (about 900
    frames of Gamma(8) noise). A cell that reads 1.05 or more holds something persistent that the ring
    does not see: a fixed spur, or a steady signal at a fixed range and speed. Returns (Doppler, range).
    Used to find the "persistent hot cells" of the round-3 diagnosis (docs/validation.md, section 8).
    """
    from radarbench import cfar as C

    from . import raw_adc_awr1843 as G

    pipe, guard, train, k_int, _n_ring, effs, rho_d = _gao_setup()
    va, ra = pipe.velocity_axis, pipe.range_axis
    exclude = np.repeat(pipe._notch[:, None], len(ra), axis=1)
    band = (
        (np.abs(va)[:, None] >= GAO_REGION["v_min"])
        & (ra >= GAO_REGION["r_min"])[None, :]
        & (ra <= GAO_REGION["r_max"])[None, :]
    )
    acc = np.zeros((len(va), len(ra)))
    n = 0
    for f in sorted(Path(seq_dir, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[::step]:
        fr = pipe.process(G.read_frame(f))
        cube, power = fr.rd_cube, fr.power
        lk0 = C.effective_looks(cube, exclude, k_int, rho_doppler=rho_d)
        if np.any(lk0 < k_int):
            cube = C.balance_channels(cube, lk0[0] < k_int, exclude, neighbours=balance_neighbours)
            power = (cube.real**2 + cube.imag**2).sum(axis=0)
        res = C.ca_cfar_2d(
            power,
            guard,
            train,
            pfa=1e-2,
            n_integrated=k_int,
            exclude=exclude,
            cell_efficiency=effs["ca"],
            equalise=True,
        )
        acc += power / res.noise
        n += 1
    m = acc / max(n, 1)
    return m / m[band].mean()


def column_share(result: dict, method: str, pfa: float, columns=GAO_REFLECTOR_COLUMNS) -> dict:
    """Share of ``result``'s false alarms (and of its scored cells) that fall in ``columns``."""
    h = np.asarray(result["hits_by_column"][method][pfa])
    c = np.asarray(result["cells_by_column"])
    sel = np.zeros(len(h), bool)
    sel[list(columns)] = True
    return {
        "hits": int(h[sel].sum()),
        "of_hits": int(h.sum()),
        "cells_share": float(c[sel].sum() / max(c.sum(), 1)),
        "ratio_in": float(h[sel].sum() / max(c[sel].sum(), 1) / pfa),
        "ratio_out": float(h[~sel].sum() / max(c[~sel].sum(), 1) / pfa),
    }


def gao_object_detections(
    seq_dirs,
    method: str = "ca",
    pfa: float = 1e-6,
    looks: str = "channels",
    step: int = 1,
    max_frames: int | None = None,
    gate_m: float = 1.0,
    signal_gate: float | None = None,
    balance_neighbours: int = 0,
) -> dict:
    """How often equalised 2-D CFAR flags the labelled object (real targets: the detection side).

    A labelled object counts as detected in a frame when any flagged cell outside the zero-speed
    notch lies within ``gate_m`` of its labelled range. Returns ``{"objects": n, "detected": k,
    "share": k / n, "looks": looks}`` (object-frames). Used to check that ``looks="measured"``
    does not cost detections.
    """
    from radarbench import cfar as C

    from . import raw_adc_awr1843 as G

    pipe, guard, train, k_int, n_ring, effs, rho_d = _gao_setup()
    fn = {"ca": C.ca_cfar_2d, "os": C.os_cfar_2d, "log": C.log_cfar_2d}[method]
    ra = pipe.range_axis
    exclude = np.repeat(pipe._notch[:, None], len(ra), axis=1)
    n = k = 0
    for seq in seq_dirs:
        labels = G.read_labels(seq)
        files = sorted(Path(seq, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[::step][:max_frames]
        for f in files:
            lab = labels.get(int(f.stem) - G.CONVENTIONS["frame_offset"])
            if not lab:
                continue
            fr = pipe.process(G.read_frame(f))
            cube, power = fr.rd_cube, fr.power
            if looks == "balanced":
                lk0 = C.effective_looks(cube, exclude, k_int, rho_doppler=rho_d, signal_gate=signal_gate)
                if np.any(lk0 < k_int):
                    cube = C.balance_channels(cube, lk0[0] < k_int, exclude, neighbours=balance_neighbours)
                    power = (cube.real**2 + cube.imag**2).sum(axis=0)
            lk = (
                C.effective_looks(cube, exclude, k_int, rho_doppler=rho_d, signal_gate=signal_gate)
                if looks in ("measured", "balanced")
                else None
            )
            res = fn(
                power,
                guard,
                train,
                pfa=pfa,
                n_integrated=k_int,
                exclude=exclude,
                cell_efficiency=effs[method],
                equalise=True,
                looks=lk,
            )
            hit_cols = np.flatnonzero((res.mask & ~exclude).any(axis=0))
            for _tid, _cls, px, py in lab:
                n += 1
                k += int(np.any(np.abs(ra[hit_cols] - math.hypot(px, py)) <= gate_m))
    return {"objects": n, "detected": k, "share": k / n if n else float("nan"), "looks": looks}


# ----------------------------------------------------------------------------- Saab 77 GHz (KTH)


def kth_false_alarms(
    recordings, methods=("ca", "log"), pfas=PFAS[:4], region: dict | None = None, guard: int = 2, train: int = 8
) -> dict:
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
    uh = {m: {p: [] for p in pfas} for m in methods}
    uc = []
    cells = segs = 0
    for rec in recordings:
        if rec["label"] not in reg["labels"]:
            continue
        x = np.asarray(rec["data"]).reshape(-1, KS.N_CELLS, KS.N_SWEEPS)
        spec = np.abs(np.fft.fftshift(np.fft.fft(x * w, axis=-1), axes=-1)) ** 2
        rc = 0
        rh = {m: dict.fromkeys(pfas, 0) for m in methods}
        for seg in spec:
            power = seg.T  # (Doppler, range cell)
            for m in methods:
                res = fns[m](
                    power, (guard, 0), (train, 0), pfa=pfas[0], n_integrated=1, wrap=(True, False), cell_efficiency=eff
                )
                z = power[rows] / res.noise[rows]
                for p in pfas:
                    k = int(np.count_nonzero(z > alphas[m][p]))
                    counts[m][p] += k
                    rh[m][p] += k
            cells += int(rows.sum()) * power.shape[1]
            rc += int(rows.sum()) * power.shape[1]
            segs += 1
        uc.append(rc)  # bootstrap unit: one recording
        for m in methods:
            for p in pfas:
                uh[m][p].append(rh[m][p])
    out = {m: summarise(counts[m], cells, uh[m], uc) for m in methods}
    out.update({"n_integrated": 1, "segments": segs, "region": reg, "cell_efficiency": eff})
    return out


# ----------------------------------------------------------------------------- Glasgow 5.8 GHz


def glasgow_waveform():
    """The Glasgow radar as RadarBench sees one map: 5.8 GHz, 400 MHz, 1 ms chirps, 128 complex samples
    at 128 kHz, 128 chirps (0.128 s), one receiver."""
    import radarbench as rb

    return rb.FMCW(
        fc=5.8e9, bandwidth=400e6, chirp_duration=1e-3, sample_rate=128e3, n_samples=128, n_chirps=128, n_rx=1
    )


def glasgow_sample(files, per_subset: int = 25, subsets=GLASGOW_TUNING_SUBSETS, seed: int = 0) -> list[dict]:
    """A fixed random sample of ``per_subset`` takes from each subset (from :func:`glasgow.list_files`)."""
    rng = np.random.default_rng(seed)
    out = []
    for si in subsets:
        fs = [f for f in files if f["subset_index"] == si]
        if fs:
            out += [fs[i] for i in rng.choice(len(fs), min(per_subset, len(fs)), replace=False)]
    return out


def _glasgow_maps(path):
    """Power maps of one take: consecutive 128-chirp maps from the default pipeline (take mean removed)."""
    import radarbench as rb

    from . import glasgow as GL

    _h, x = GL.read_dat(path)
    x = x - x.mean()
    pipe = rb.RadarPipeline(glasgow_waveform(), rb.PipelineSettings(max_detections=1))
    n = pipe.wf.n_chirps
    return pipe, [pipe.process(x[b * n : (b + 1) * n][None]).power for b in range(x.shape[0] // n)]


def glasgow_false_alarms(
    files, methods=("ca", "os", "log"), pfas=PFAS, equalise: bool = True, region: dict | None = None
) -> dict:
    """Measured false-alarm rates of 2-D CFAR on the Glasgow radar's fast-speed cells (K = 1).

    Region and split fixed before any rate was looked at (module docstring). Bootstrap unit: one
    take. Returns ``{method: rows}`` plus ``takes``, ``maps``, ``per_take`` (file name, subset,
    cells, CA hits at each pfa) and ``region``.
    """
    import radarbench as rb
    from radarbench import cfar as C
    from radarbench.pipeline import os_train_efficiency

    reg = dict(GLASGOW_REGION, **(region or {}))
    wf = glasgow_waveform()
    pipe = rb.RadarPipeline(wf, rb.PipelineSettings(max_detections=1))
    guard, train = tuple(pipe.settings.cfar_guard), tuple(pipe.settings.cfar_train)
    n_ring = len(C.ring_offsets(guard, train))
    eff_ca = pipe._train_efficiency(guard, train)
    effs = {
        "ca": eff_ca,
        "log": eff_ca,
        "os": os_train_efficiency(wf, rb.PipelineSettings(cfar_method="os"), pipe.range_window, guard, train),
    }
    alphas = {m: _alphas(m, n_ring, effs[m], 1, pfas) for m in methods}
    fns = {"ca": C.ca_cfar_2d, "os": C.os_cfar_2d, "log": C.log_cfar_2d}
    va = pipe.velocity_axis
    r0, r1 = reg["range_bins"]
    cols = np.zeros(wf.n_samples, bool)
    cols[r0:r1] = True
    score = (np.abs(va) >= reg["v_min"])[:, None] & cols[None, :]
    exclude = np.repeat(pipe._notch[:, None], wf.n_samples, axis=1)
    counts = {m: dict.fromkeys(pfas, 0) for m in methods}
    uh = {m: {p: [] for p in pfas} for m in methods}
    uc, per_take = [], []
    cells = maps = 0
    for f in files:
        _pipe, pm = _glasgow_maps(f["path"])
        th = {m: dict.fromkeys(pfas, 0) for m in methods}
        tc = 0
        for power in pm:
            s2 = C.gain_log_variance(power, exclude) if equalise else 0.0
            for m in methods:
                res = fns[m](
                    power,
                    guard,
                    train,
                    pfa=pfas[0],
                    n_integrated=1,
                    exclude=exclude,
                    cell_efficiency=effs[m],
                    equalise=equalise,
                )
                z = power[score] / res.noise[score]
                for p in pfas:
                    k = int(np.count_nonzero(z > alphas[m][p] * _gain_factor(alphas[m], m, p, s2, n_ring, effs[m], 1)))
                    th[m][p] += k
            tc += int(score.sum())
            maps += 1
        cells += tc
        uc.append(tc)
        for m in methods:
            for p in pfas:
                counts[m][p] += th[m][p]
                uh[m][p].append(th[m][p])
        per_take.append(
            {
                "file": Path(f["path"]).name,
                "subset": f["subset_index"],
                "cells": tc,
                "hits": [th[methods[0]][p] for p in pfas],
            }
        )
    out = {m: summarise(counts[m], cells, uh[m], uc) for m in methods}
    out.update(
        {"n_integrated": 1, "takes": len(uc), "maps": maps, "region": reg, "equalise": equalise, "per_take": per_take}
    )
    return out


def glasgow_doppler_line_db(path, region: dict | None = None) -> float:
    """Strongest Doppler line in a take's fast-speed cells: the take-mean power of the scored speed rows
    (averaged over the scored range bins), its highest row over its median row, in dB.

    Thermal noise averaged over a take's ~50-80 maps x 108 range bins is flat to well under 0.5 dB,
    so a line several dB high is a persistent signal (a spur or interference tone), not noise.
    """
    reg = dict(GLASGOW_REGION, **(region or {}))
    pipe, pm = _glasgow_maps(path)
    rows = np.abs(pipe.velocity_axis) >= reg["v_min"]
    r0, r1 = reg["range_bins"]
    prof = np.mean([p[rows, r0:r1].mean(axis=1) for p in pm], axis=0)
    return float(10 * np.log10(prof.max() / np.median(prof)))


# ----------------------------------------------------------------------------- simulation: looks= options


def simulated_looks_study(seed: int = 5) -> dict:
    """Detection and false alarms of the ``looks`` options in simulation (independent review, December 2026).

    8 channels of white noise through a Hann Doppler FFT (256 x 128 cells). Cases, in this order
    (one random stream, so the numbers repeat exactly):

    * ``pd_unequal``: one channel 2x in amplitude (4x power) in columns 50-59, a point target in each
      (per-channel SNR 1.5 per cell), 150 maps, design 1e-4;
    * ``pd_normal``: the same target in ordinary columns 80-89;
    * ``pd_coherent_column``: a weak echo spread along column 70 and seen alike by every channel (a
      small drone's body line inside its own rotor-spread column) plus the point target there, 200 maps;
    * ``fa_unequal`` / ``fa_normal``: false-alarm ratio at 1e-3 in those columns, no target, 60 maps.

    Each gives the value for ``channels`` (8 looks), ``measured``, ``balanced``, and both again with
    ``signal_gate=0.5`` (``*_gate``).
    """
    from radarbench import cfar as C

    rng = np.random.default_rng(seed)
    K, NC, NR = 8, 256, 128
    w = np.hanning(NC)
    rho = window_power_correlation(w, 16)
    modes = ("channels", "measured", "balanced", "measured_gate", "balanced_gate")

    def frame(sc, tgt_cols, snr, spread=None):
        x = (rng.standard_normal((K, NC, NR)) + 1j * rng.standard_normal((K, NC, NR))) / np.sqrt(2) * sc[:, None, :]
        X = np.fft.fftshift(np.fft.fft(x * w[None, :, None], axis=1), axes=1)
        st = np.exp(1j * rng.uniform(0, 2 * np.pi, K))
        if spread is not None:
            col, amp = spread
            X[:, :, col] += (
                amp * st[:, None] * np.exp(1j * rng.uniform(0, 2 * np.pi, NC))[None, :] * np.sqrt(np.sum(w**2))
            )
        for c in tgt_cols:
            X[:, 64, c] += np.sqrt(snr * np.sum(w**2)) * st * np.exp(1j * rng.uniform(0, 2 * np.pi))
        return X

    def masks(X0, pfa):
        out = {}
        for m in modes:
            X = X0
            g = 0.5 if m.endswith("_gate") else None
            if m.startswith("balanced"):
                lk0 = C.effective_looks(X, rho_doppler=rho, signal_gate=g)
                X = C.balance_channels(X, lk0[0] < K)
            P = (np.abs(X) ** 2).sum(0)
            lk = None if m == "channels" else C.effective_looks(X, rho_doppler=rho, signal_gate=g)
            out[m] = C.ca_cfar_2d(
                P, (2, 2), (4, 8), pfa=pfa, n_integrated=K, looks=lk, cell_efficiency=0.7, equalise=True
            ).mask
        return out

    def pd(sc, cols, snr, spread=None, n=150, pfa=1e-4):
        d = dict.fromkeys(modes, 0)
        for _ in range(n):
            for m, mk in masks(frame(sc, cols, snr, spread), pfa).items():
                d[m] += int(mk[64, cols].sum())
        return {m: v / (n * len(cols)) for m, v in d.items()}

    def fa(sc, cols, n=60, pfa=1e-3):
        d = dict.fromkeys(modes, 0)
        for _ in range(n):
            for m, mk in masks(frame(sc, [], 0), pfa).items():
                d[m] += int(mk[:, cols].sum())
        return {m: v / (n * NC * len(cols)) / pfa for m, v in d.items()}

    sc = np.ones((K, NR))
    sc[0, 50:60] = 2.0
    ones = np.ones((K, NR))
    out = {
        "pd_unequal": pd(sc, list(range(50, 60)), 1.5),
        "pd_normal": pd(ones, list(range(80, 90)), 1.5),
        "pd_coherent_column": pd(ones, [70], 1.5, spread=(70, 0.7), n=200),
    }
    out["fa_unequal"] = fa(sc, list(range(50, 60)))
    out["fa_normal"] = fa(ones, list(range(80, 90)))
    return out


# ----------------------------------------------------------------------------- Rad-R (tried, December 2026)


def radr_capture_summary(path, capture: str, step: int = 4) -> dict:
    """Why the Rad-R cascaded 77 GHz radar (Hugging Face ``radr-anon-2026/radr``, ``training_cache.h5``,
    CC BY 4.0) cannot supply noise-only cells: maps of one capture (Tx 0, 16 receivers, 64 chirps x
    256 samples; Hann windows, static clutter removed, powers of the 16 receivers added), every
    ``step``-th frame. Returns the Doppler profile's highest row over its median (dB, averaged over
    range bins 20-235), the strongest range bin of the moving power over the median bin (dB), and
    the share of non-zero-speed cells more than 13 dB (20x) above the map's median. On thermal
    noise the first two are well under 1 dB and the share is ~1e-8.
    """
    import h5py

    with h5py.File(path, "r") as f:
        cap = np.asarray(f["capture"]).astype(str)
        idx = np.flatnonzero(cap == capture)[::step]
        wr, wd = np.hanning(256), np.hanning(64)
        maps = []
        for i in idx:
            x = f["iq"][i].astype(np.complex128)  # (chirp, sample, receiver)
            x = x - x.mean(axis=1, keepdims=True)
            r = np.fft.fft(x * wr[None, :, None], axis=1)
            r = r - r.mean(axis=0, keepdims=True)  # static clutter removal
            d = np.fft.fftshift(np.fft.fft(r * wd[:, None, None], axis=0), axes=0)
            maps.append((np.abs(d) ** 2).sum(axis=-1))
    p = np.array(maps)[:, :, 20:236]
    moving = np.r_[0:28, 36:64]
    dprof = p.mean(axis=(0, 2))
    rprof = np.median(p[:, moving], axis=(0, 1))
    fl = np.median(p)
    return {
        "maps": len(idx),
        "doppler_line_db": float(10 * np.log10(dprof.max() / np.median(dprof))),
        "range_bump_db": float(10 * np.log10(rprof.max() / np.median(rprof))),
        "share_above_20x": float((p[:, moving] / fl > 20).mean()),
    }


def format_table(name: str, result: dict, methods) -> str:
    """Plain-text table of a result from :func:`gao_false_alarms`, :func:`kth_false_alarms` or
    :func:`glasgow_false_alarms`."""
    lines = [f"{name}: K = {result['n_integrated']}"]
    for m in methods:
        for r in result[m]:
            lo, hi = r["ratio_ci95"]
            boot = r.get("ratio_ci95_boot")
            bs = f" boot {boot[0]:.2f}-{boot[1]:.2f} over {r['units']} units" if boot else ""
            lines.append(
                f"  {m:3s} pfa={r['pfa']:.0e} cells={r['cells']:>10d} hits={r['false_alarms']:>7d} "
                f"expected={r['expected']:.1f} ratio={r['ratio']:.2f} (95% Clopper-Pearson {lo:.2f}-{hi:.2f}{bs})"
            )
    return "\n".join(lines)
