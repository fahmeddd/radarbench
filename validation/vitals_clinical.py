"""Clinical radar vital signs (Schellenberger et al. 2020, Scientific Data 7:291):
heart and breathing rate from a 24 GHz CW radar, checked against ECG and thoracic impedance.

First principles
----------------
**What the data are.** Thirty healthy volunteers lay on a tilt table in a
clinic. A 24 GHz continuous-wave radar (six-port receiver, I and Q channels at
2 kHz) looked at the chest from about 40 cm, aimed at the spot where heart
sounds were strongest. A clinical monitor recorded, in sync, two ECG leads
(stored at 2 kHz), impedance cardiography (ICG), continuous blood pressure, and
the thorax's base impedance ``Z0`` (100 Hz). Scenarios: Resting (about 10 min
lying still), Valsalva, Apnea (breath holds: the volunteer pressed a button,
``tfm_intervention``, for as long as they held their breath), and tilt up/down.
This module scores **Resting** and **Apnea**. The data set's own notes say
subjects 1-3 did no apnea test. Files: ``GDNxxxx/GDNxxxx_1_Resting.mat`` and
``GDNxxxx/GDNxxxx_3_Apnea.mat`` (MATLAB v5: plain arrays, read with SciPy).

**Truth.**

* *Heart rate* comes from the ECG. Each heartbeat starts with an electrical
  spike, the R peak of the QRS complex; the time between two R peaks is one
  beat interval, and 60 / (mean interval) is the heart rate. The R peaks are
  found by :func:`detect_r_peaks`, our own implementation of the classic
  Pan-Tompkins steps (1985): band-pass 5-15 Hz (where QRS energy lives, above
  the slow T wave and baseline wander, below muscle noise), differentiate
  (QRS is the steepest part), square (all positive, big slopes emphasised),
  integrate over 150 ms (one QRS width), then pick peaks with adaptive
  signal/noise thresholds, a 200 ms refractory time and a search-back for
  missed beats. The lead (I or II) with the more regular beat series is used.
* *Breathing reference* comes from ``Z0``: air in the lungs raises the chest's
  electrical impedance, so Z0 rises and falls with every breath. Rate from Z0
  uses the same spectral estimator as the radar, so the comparison measures
  agreement of two signals under one method (see "no firm truth" below).

**Scoring.** Sliding windows (default 20 s every 5 s for heart rate, 30 s for
breathing). In each window: radar heart rate from the short-time tracker of
:func:`radarbench.vitals.estimate_vitals` (spectral tracker fused with beat
counting) and from the spectral tracker alone, against the ECG rate of the same
window. Errors in beats per minute: bias, MAE, RMSE, the share of windows
within +/-5 beats/min, and the share off by a factor of about 2 (the
heartbeat's 2nd harmonic, or half the rate, picked instead). Beat-to-beat
intervals: each radar beat is matched to an ECG beat (the radar's pulse comes a
roughly fixed delay after the R peak, the time the pressure wave needs; that
delay is estimated per recording and removed), and the intervals of
consecutive matched beats are compared in milliseconds.

**What the paper reports** (quoted exactly; Technical Validation,
"Correlation of radar and ECG interbeat-intervals", Fig. 5), for interbeat
intervals from the authors' own radar processing vs ECG: "a very high Pearson
correlation coefficient of R = 96.12% (p < 0.001)" (Fig. 5a); "The mean
difference is 2.8 ms", limits of agreement "-72.5 ms and 78.1 ms" (Fig. 5b);
"11598 values of the total 18297, which corresponds to about 63.4%, deviate
less than 10 ms" and "96% of the values deviate less than 50 ms" (Fig. 5c);
"For the majority of the test persons the RMSE is below 25 ms in the resting
scenario" (Fig. 5d). We found no heart-rate or breathing-rate comparison.

**Breathing has no firm truth here.** The impedance-derived rate depends on
how it is measured: on 4 of 10 resting volunteers a spectral peak and a
zero-crossing count of the same Z0 signal disagree (GDN0008 6.8 vs 13.9 /min,
GDN0009 7.6 vs 13.6, GDN0006 12.0 vs 14.2, GDN0003 6.3 vs 7.8; measured
in a separate check). Breathing results are therefore *agreement with a reference
estimate* (the same spectral tracker on Z0), not accuracy.

RadarBench is a research and education tool, not a medical device; don't use
it for diagnosis or monitoring.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radarbench import vitals as vs

WAVELENGTH = 299_792_458.0 / 24.0e9  # 24 GHz ISM band; the paper gives "24 GHz"
SCENARIOS = ("Resting", "Apnea")


# -----------------------------------------------------------------------------
# finding and reading the files
# -----------------------------------------------------------------------------


def data_dir(root: str | os.PathLike | None = None) -> Path | None:
    """The folder holding ``GDN0001/``, ``GDN0002/``, ... or None.

    Looks at ``root``, else ``$RADARBENCH_VITALS_DIR``, else
    ``$RADARBENCH_DATA_DIR/vitals``.
    """
    cands = []
    if root is not None:
        cands.append(Path(root))
    if os.environ.get("RADARBENCH_VITALS_DIR"):
        cands.append(Path(os.environ["RADARBENCH_VITALS_DIR"]))
    if os.environ.get("RADARBENCH_DATA_DIR"):
        cands.append(Path(os.environ["RADARBENCH_DATA_DIR"]) / "vitals")
    for c in cands:
        if c.is_dir() and any(c.glob("GDN*/GDN*_*.mat")):
            return c
    return None


def list_recordings(root=None, scenarios=SCENARIOS) -> list[dict]:
    """``[{"subject": "GDN0004", "scenario": "Apnea", "path": Path}, ...]`` sorted by subject."""
    d = data_dir(root)
    if d is None:
        return []
    out = []
    for p in sorted(d.glob("GDN*/GDN*_*.mat")):
        parts = p.stem.split("_")
        if len(parts) >= 3 and parts[-1] in scenarios:
            out.append({"subject": parts[0], "scenario": parts[-1], "path": p})
    return out


@dataclass
class Recording:
    subject: str
    scenario: str
    fs_radar: float
    iq: np.ndarray
    fs_ecg: float
    ecg: tuple
    fs_z0: float
    z0: np.ndarray
    fs_intervention: float
    intervention: np.ndarray

    @property
    def duration_s(self) -> float:
        return len(self.iq) / self.fs_radar


def _fill_nan(x: np.ndarray) -> np.ndarray:
    """Bridge missing samples (NaN; a few files have short gaps) by linear interpolation."""
    bad = ~np.isfinite(x)
    if bad.any() and not bad.all():
        x = x.copy()
        k = np.flatnonzero(~bad)
        x[bad] = np.interp(np.flatnonzero(bad), k, x[k])
    return x


def load_recording(path) -> Recording:
    """Read one ``.mat`` file (needs SciPy: ``pip install scipy``)."""
    try:
        from scipy.io import loadmat
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("reading the .mat files needs SciPy: pip install scipy") from exc
    m = loadmat(str(path), squeeze_me=True)
    # names come from the file name: the stored measurement_info has at least one typo ("GND0006")
    stem = Path(path).stem.split("_")
    subject, scenario = stem[0], stem[-1]
    f = lambda k: float(np.asarray(m[k]).item())  # noqa: E731
    arr = lambda k: _fill_nan(np.asarray(m[k], float).ravel())  # noqa: E731
    return Recording(
        subject,
        scenario,
        f("fs_radar"),
        arr("radar_i") + 1j * arr("radar_q"),
        f("fs_ecg"),
        (arr("tfm_ecg1"), arr("tfm_ecg2")),
        f("fs_z0"),
        arr("tfm_z0"),
        f("fs_intervention"),
        arr("tfm_intervention"),
    )


# -----------------------------------------------------------------------------
# ECG truth: a Pan-Tompkins-style R-peak detector
# -----------------------------------------------------------------------------


def detect_r_peaks(ecg, fs: float, fs_work: float = 500.0) -> np.ndarray:
    """R-peak times (s) of an ECG lead, Pan-Tompkins style (our own implementation).

    1. Block-average to about ``fs_work`` and band-pass 5-15 Hz (zero phase).
    2. Five-point derivative, squared.
    3. Moving-window integration over 150 ms (centred, so no delay).
    4. Peaks of the integrated signal at least 200 ms apart (the heart cannot
       beat again sooner: refractory period). Adaptive levels: a peak above
       ``THR = NL + 0.25 (SL - NL)`` is a beat and updates the signal level
       ``SL <- 0.125 peak + 0.875 SL``; otherwise it updates the noise level NL.
    5. Search-back: if no beat is found for 1.66 x the recent mean interval, the
       largest peak in that gap above THR/2 is taken.
    6. T-wave check: a candidate within 360 ms of the previous beat whose
       steepest slope is under half that of the previous beat is a T wave.
    7. Each beat is placed at the largest absolute value of the band-passed ECG
       within +/-75 ms (the R peak), refined by parabolic interpolation.
    """
    factor = max(1, int(round(fs / fs_work)))
    x = vs._decimate(np.asarray(ecg, float), factor)
    f = fs / factor
    bp = vs.bandpass(x, f, 5.0, 15.0, order=2)
    d = np.zeros_like(bp)
    d[2:-2] = (-bp[:-4] - 2 * bp[1:-3] + 2 * bp[3:-1] + bp[4:]) * f / 8.0
    sq = d * d
    w = max(1, int(0.150 * f))
    mwi = np.convolve(sq, np.ones(w) / w, mode="same")
    loc = np.flatnonzero((mwi[1:-1] >= mwi[:-2]) & (mwi[1:-1] > mwi[2:])) + 1
    refr = int(0.200 * f)
    # keep the biggest peak in every 200 ms neighbourhood
    order = loc[np.argsort(-mwi[loc])]
    taken = np.zeros(len(mwi), bool)
    cand = []
    for k in order:
        if not taken[k]:
            cand.append(k)
            taken[max(0, k - refr) : k + refr + 1] = True
    cand = np.sort(np.array(cand, int))
    if len(cand) < 3:
        return np.zeros(0)
    init = mwi[cand[cand < 2 * f]] if np.any(cand < 2 * f) else mwi[cand[:4]]
    sl, nl = float(np.max(init)) * 0.5, float(np.mean(init)) * 0.25
    beats, slopes = [], []
    last_noise = []
    i = 0
    while i < len(cand):
        k = cand[i]
        thr = nl + 0.25 * (sl - nl)
        lo, hi = max(0, k - w), min(len(d), k + 1)
        slope = float(np.max(np.abs(d[lo:hi]))) if hi > lo else 0.0
        if mwi[k] > thr:
            if beats and (k - beats[-1]) < 0.36 * f and slope < 0.5 * slopes[-1]:
                nl = 0.125 * mwi[k] + 0.875 * nl  # a T wave
            else:
                beats.append(k)
                slopes.append(slope)
                sl = 0.125 * mwi[k] + 0.875 * sl
                last_noise = []
        else:
            nl = 0.125 * mwi[k] + 0.875 * nl
            last_noise.append(k)
        # search-back
        if len(beats) >= 3:
            rr = np.mean(np.diff(beats[-9:]))
            nxt = cand[i + 1] if i + 1 < len(cand) else None
            if nxt is not None and nxt - beats[-1] > 1.66 * rr:
                gap = [c for c in last_noise if c > beats[-1] + refr and mwi[c] > 0.5 * thr]
                if gap:
                    kk = max(gap, key=lambda c: mwi[c])
                    beats.append(kk)
                    beats.sort()
                    slopes.append(slope)
                    sl = 0.25 * mwi[kk] + 0.75 * sl
                    last_noise = []
        i += 1
    beats = np.array(sorted(set(beats)), int)
    # locate R: polarity from the median sign of the band-passed peaks
    half = int(0.075 * f)
    pol = (
        np.sign(
            np.median(
                [
                    bp[max(0, b - half) : b + half + 1][np.argmax(np.abs(bp[max(0, b - half) : b + half + 1]))]
                    for b in beats
                ]
            )
        )
        or 1.0
    )
    t = []
    for b in beats:
        lo = max(1, b - half)
        seg = pol * bp[lo : min(len(bp) - 1, b + half + 1)]
        k = lo + int(np.argmax(seg))
        a, c0, c = pol * bp[k - 1], pol * bp[k], pol * bp[k + 1]
        den = a - 2 * c0 + c
        t.append((k + (0.5 * (a - c) / den if den < 0 else 0.0) + 0.5) * factor / fs - 0.5 / fs)
    return np.array(t)


def _irregularity(r):
    rr = np.diff(r)
    if len(rr) < 5:
        return np.inf
    med = np.median(rr)
    return float(np.mean(np.abs(rr - med) > 0.3 * med))


def ecg_beats(rec: Recording) -> tuple[np.ndarray, int]:
    """R-peak times from the more regular of the two leads; returns ``(times, lead_number)``."""
    best = None
    for i, lead in enumerate(rec.ecg, 1):
        r = detect_r_peaks(lead, rec.fs_ecg)
        score = _irregularity(r)
        if best is None or score < best[0]:
            best = (score, r, i)
    return best[1], best[2]


def breath_holds(rec: Recording, threshold: float | None = None) -> list[tuple[float, float]]:
    """``[(start, end), ...]`` (s) while the apnea button was pressed (the voltage drops)."""
    v = rec.intervention
    if threshold is None:
        hi, lo = np.percentile(v, 99), np.percentile(v, 1)
        if hi - lo < 0.5:
            return []
        threshold = 0.5 * (hi + lo)
    on = v < threshold
    edges = np.flatnonzero(np.diff(on.astype(int)))
    starts = list(edges[~on[edges]] + 1) if len(edges) else []
    ends = list(edges[on[edges]] + 1) if len(edges) else []
    if on[0]:
        starts = [0] + starts
    if on[-1]:
        ends = ends + [len(v)]
    return [(s / rec.fs_intervention, e / rec.fs_intervention) for s, e in zip(starts, ends)]


# -----------------------------------------------------------------------------
# scoring
# -----------------------------------------------------------------------------


def _rate_between(beats, t0, t1):
    b = beats[(beats >= t0) & (beats <= t1)]
    if len(b) < 3:
        return float("nan")
    rr = np.diff(b)
    med = np.median(rr)
    if np.any(np.abs(rr - med) > 0.4 * med):  # missed/extra R peak: do not trust this window's truth
        return float("nan")
    return 60.0 / float(rr.mean())


def match_beats(radar_beats, ecg_r, max_offset_frac: float = 0.3):
    """Pair radar beats with ECG beats after removing the recording's typical radar-after-R delay.

    Returns ``(pairs, delay_s)``; ``pairs`` is an ``(n, 2)`` array of (ecg_index, radar_index).
    """
    rb, er = np.asarray(radar_beats), np.asarray(ecg_r)
    if len(rb) < 3 or len(er) < 3:
        return np.zeros((0, 2), int), float("nan")
    rr = float(np.median(np.diff(er)))
    # delay of each radar beat after the preceding R peak, wrapped into one beat period
    k = np.searchsorted(er, rb) - 1
    ok = k >= 0
    lag = rb[ok] - er[k[ok]]
    ang = 2 * np.pi * lag / rr
    delay = float((np.angle(np.mean(np.exp(1j * ang))) % (2 * np.pi)) * rr / (2 * np.pi))
    pairs = []
    shifted = rb - delay
    for i, t in enumerate(er):
        j = int(np.argmin(np.abs(shifted - t)))
        if abs(shifted[j] - t) <= max_offset_frac * rr:
            pairs.append((i, j))
    pairs = np.array(pairs, int).reshape(-1, 2)
    # one radar beat per ECG beat
    if len(pairs):
        _, first = np.unique(pairs[:, 1], return_index=True)
        pairs = pairs[np.sort(first)]
    return pairs, delay


def ibi_agreement(radar_beats, ecg_r) -> dict:
    """Interval agreement (ms) for consecutive matched beats: bias, RMSE, % within 10/50 ms, coverage."""
    pairs, delay = match_beats(radar_beats, ecg_r)
    if len(pairs) < 3:
        return {
            "n": 0,
            "coverage": 0.0,
            "delay_ms": float("nan"),
            "bias_ms": float("nan"),
            "rmse_ms": float("nan"),
            "within_10ms": float("nan"),
            "within_50ms": float("nan"),
            "corr": float("nan"),
            "loa_ms": (float("nan"), float("nan")),
        }
    cons = np.flatnonzero((np.diff(pairs[:, 0]) == 1) & (np.diff(pairs[:, 1]) == 1))
    ie = np.diff(np.asarray(ecg_r))[pairs[cons, 0]]
    ir = np.diff(np.asarray(radar_beats))[pairs[cons, 1]]
    e = 1e3 * (ir - ie)
    sd = float(e.std())
    return {
        "n": int(len(e)),
        "coverage": float(len(e) / max(1, len(ecg_r) - 1)),
        "delay_ms": 1e3 * delay,
        "bias_ms": float(e.mean()),
        "rmse_ms": float(np.sqrt(np.mean(e**2))),
        "within_10ms": float(np.mean(np.abs(e) <= 10)),
        "within_50ms": float(np.mean(np.abs(e) <= 50)),
        "corr": float(np.corrcoef(ir, ie)[0, 1]) if len(e) > 2 else float("nan"),
        "loa_ms": (float(e.mean() - 1.96 * sd), float(e.mean() + 1.96 * sd)),
    }


def rate_errors(est, truth, tol: float = 5.0) -> dict:
    """bias, MAE, RMSE (per minute), the share within +/-``tol`` and the share off by a factor ~2
    (``octave``: 2f or f/2 picked) over windows where both exist."""
    est, truth = np.asarray(est, float), np.asarray(truth, float)
    ok = np.isfinite(est) & np.isfinite(truth)
    e = est[ok] - truth[ok]
    if not len(e):
        return {
            "n": 0,
            "bias": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "within": float("nan"),
            "octave": float("nan"),
        }
    ratio = est[ok] / truth[ok]
    octave = (np.abs(ratio - 2) < 0.2) | (np.abs(ratio - 0.5) < 0.05)
    return {
        "n": int(len(e)),
        "bias": float(e.mean()),
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "within": float(np.mean(np.abs(e) <= tol)),
        "octave": float(np.mean(octave)),
    }


def evaluate_recording(
    rec: Recording,
    window_s: float = 20.0,
    hop_s: float = 5.0,
    breathing_window_s: float = 30.0,
    harmonics: str = "subtract",
) -> dict:
    """Score one recording; returns per-window arrays and summary numbers (see module docstring).

    ``harmonics`` is passed to :func:`radarbench.vitals.estimate_vitals` (compare
    ``"subtract"``, ``"none"`` and the naive ``"reject"``).
    """
    v = vs.estimate_vitals(rec.iq, rec.fs_radar, WAVELENGTH, window_s=window_s, hop_s=hop_s, harmonics=harmonics)
    r_peaks, lead = ecg_beats(rec)
    # heart rate per window: fused track, spectral track alone, ECG truth
    tw = v.heart_track.times_s
    hr_track = v.heart_track.rate_bpm
    half = window_s / 2
    hr_ecg = np.array([_rate_between(r_peaks, c - half, c + half) for c in tw])
    nw = int(round(window_s * v.fs))
    hr_plain = v.heart_track_spectral.rate_bpm  # the spectral tracker alone, before fusing with beat counting
    motion_w = np.array([float(v.motion[max(0, int(round((c - half) * v.fs))) :][:nw].mean()) for c in tw])
    # breathing: radar vs impedance, same estimator, longer windows; skip windows touching a breath hold
    holds = breath_holds(rec) if rec.scenario == "Apnea" else []
    z0f = vs.bandpass(rec.z0, rec.fs_z0, *vs.BREATHING_BAND)
    zb = vs.track_rate(z0f, rec.fs_z0, vs.BREATHING_BAND, breathing_window_s, hop_s, max_jump_bpm_per_s=1.0)
    rb = vs.track_rate(v.breathing_mm, v.fs, vs.BREATHING_BAND, breathing_window_s, hop_s, max_jump_bpm_per_s=1.0)
    n = min(len(zb.times_s), len(rb.times_s))
    bt, br_radar, br_z0 = rb.times_s[:n], rb.rate_bpm[:n], zb.rate_bpm[:n]
    hb = breathing_window_s / 2
    in_hold = np.array([any(min(c + hb, e) - max(c - hb, s) > 0 for s, e in holds) for c in bt], bool)
    br_radar_s = np.where(in_hold, np.nan, br_radar)
    ibi = ibi_agreement(v.beat_times_s, r_peaks)
    hold_w = np.array([any(min(c + half, e) - max(c - half, s) > 0.5 * window_s for s, e in holds) for c in tw])
    return {
        "subject": rec.subject,
        "scenario": rec.scenario,
        "duration_s": rec.duration_s,
        "ecg_lead": lead,
        "n_r_peaks": int(len(r_peaks)),
        "vitals": v,
        "t": tw,
        "hr_ecg": hr_ecg,
        "hr_track": hr_track,
        "hr_plain": hr_plain,
        "motion": motion_w,
        "hold": hold_w,
        "hr_track_err": rate_errors(hr_track, hr_ecg),
        "hr_plain_err": rate_errors(hr_plain, hr_ecg),
        "hr_hold_err": rate_errors(hr_track[hold_w], hr_ecg[hold_w]) if hold_w.any() else rate_errors([], []),
        "bt": bt,
        "br_radar": br_radar,
        "br_z0": br_z0,
        "br_in_hold": in_hold,
        "br_err": rate_errors(br_radar_s, br_z0, tol=2.0),
        "holds": holds,
        "ibi": ibi,
        "quality": v.quality,
        "flags": v.flags,
    }


def evaluate(root=None, scenarios=SCENARIOS, subjects=None, **kw) -> list[dict]:
    """:func:`evaluate_recording` for every Resting/Apnea file found (optionally only ``subjects``)."""
    out = []
    for item in list_recordings(root, scenarios):
        if subjects is not None and item["subject"] not in subjects:
            continue
        out.append(evaluate_recording(load_recording(item["path"]), **kw))
    return out


def pooled(results: list[dict], scenario: str | None = None) -> dict:
    """Errors pooled over all windows (and beat intervals) of the chosen recordings."""
    rs = [r for r in results if scenario is None or r["scenario"] == scenario]
    if not rs:
        return {}
    cat = lambda k: np.concatenate([np.asarray(r[k], float) for r in rs])  # noqa: E731
    br_r = np.concatenate([np.where(r["br_in_hold"], np.nan, r["br_radar"]) for r in rs])
    out = {
        "recordings": len(rs),
        "hr_track": rate_errors(cat("hr_track"), cat("hr_ecg")),
        "hr_plain": rate_errors(cat("hr_plain"), cat("hr_ecg")),
        "br": rate_errors(br_r, cat("br_z0"), tol=2.0),
    }
    ibis = [r["ibi"] for r in rs if r["ibi"]["n"]]
    if ibis:
        w = np.array([i["n"] for i in ibis], float)
        out["ibi"] = {
            "n": int(w.sum()),
            "bias_ms": float(np.sum(w * [i["bias_ms"] for i in ibis]) / w.sum()),
            "rmse_ms": float(math.sqrt(np.sum(w * np.square([i["rmse_ms"] for i in ibis])) / w.sum())),
            "within_10ms": float(np.sum(w * [i["within_10ms"] for i in ibis]) / w.sum()),
            "within_50ms": float(np.sum(w * [i["within_50ms"] for i in ibis]) / w.sum()),
            "coverage": float(np.mean([i["coverage"] for i in ibis])),
        }
    return out


def format_report(results: list[dict]) -> str:
    """Markdown tables: per recording, then pooled per scenario."""
    lines = [
        "| subject | scenario | HR truth (ECG) | HR bias | HR MAE | HR RMSE | within 5/min | 2x/half | spectral-only MAE "
        "| IBI RMSE ms | IBI within 50 ms | BR diff vs Z0 | BR agree 2/min | quality |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        e, p, b, i = r["hr_track_err"], r["hr_plain_err"], r["br_err"], r["ibi"]
        lines.append(
            f"| {r['subject']} | {r['scenario']} | {np.nanmean(r['hr_ecg']):.1f} | {e['bias']:+.1f} | "
            f"{e['mae']:.1f} | {e['rmse']:.1f} | {100 * e['within']:.0f} % | {100 * e['octave']:.0f} % | "
            f"{p['mae']:.1f} | "
            f"{i['rmse_ms']:.0f} | {100 * i['within_50ms']:.0f} % | {b['mae']:.1f} | "
            f"{100 * b['within']:.0f} % | {r['quality']} |"
        )
    lines += [
        "",
        "| pooled | windows | HR bias | HR MAE | HR RMSE | within 5/min | 2x/half | spectral-only MAE | spectral-only within 5 "
        "| IBI n | IBI bias ms | IBI RMSE ms | IBI within 50 ms | BR diff vs Z0 | BR agree 2/min |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sc in sorted({r["scenario"] for r in results}, reverse=True) + [None]:
        p = pooled(results, sc)
        if not p:
            continue
        e, q, b, i = p["hr_track"], p["hr_plain"], p["br"], p.get("ibi", {})
        lines.append(
            f"| {sc or 'all'} | {e['n']} | {e['bias']:+.2f} | {e['mae']:.2f} | {e['rmse']:.2f} | "
            f"{100 * e['within']:.1f} % | {100 * e['octave']:.1f} % | "
            f"{q['mae']:.2f} | {100 * q['within']:.1f} % | {i.get('n', 0)} | "
            f"{i.get('bias_ms', float('nan')):+.1f} | {i.get('rmse_ms', float('nan')):.0f} | "
            f"{100 * i.get('within_50ms', float('nan')):.0f} % | {b['mae']:.2f} | {100 * b['within']:.0f} % |"
        )
    return "\n".join(lines)
