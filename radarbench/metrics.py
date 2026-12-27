"""Score detections and tracks against ground truth — range AND velocity.

Range alone can look perfect while velocity is wrong (for example, aliased
Doppler or a sign flip), so every comparison here reports the radial-velocity
error (Doppler minus truth) next to range and angle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .detection import Detection
from .simulate import Target
from .tracking import Track, TrackScorer, gospa, ospa, score_tracks  # noqa: F401  (re-exported)


@dataclass
class MatchResult:
    """Errors for one truth object (estimate minus truth)."""

    truth: Target
    matched: bool
    range_error: float = float("nan")
    velocity_error: float = float("nan")
    angle_error_deg: float = float("nan")
    snr_db: float = float("nan")


def match_detections(
    detections: Sequence[Detection],
    truth: Sequence[Target],
    max_range_error: float = 5.0,
    max_velocity_error: float = 3.0,
) -> list[MatchResult]:
    """Match each truth target to the nearest detection in (range, velocity).

    Distance is normalised by the tolerances, and each detection is used once.
    Truth is evaluated at mid-frame (``target.at(wf.dwell_time / 2)``) because
    the range and Doppler FFTs average echoes over the whole dwell, which matches
    the target's state at the middle of that interval.

    Examples
    --------
    >>> import radarbench as rb
    >>> wf = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6,
    ...                idle_time=10e-6, sample_rate=10e6, n_samples=256, n_chirps=128)
    >>> tgt = rb.Target(range=20.0, velocity=3.0, snr_db=20, label="walker")
    >>> dets = rb.RadarPipeline(wf).process(rb.simulate_frame(wf, [tgt], rng=0)).detections
    >>> m = rb.match_detections(dets, [tgt.at(wf.dwell_time / 2)])[0]
    >>> m.matched
    True
    >>> # errors are measured minus truth; both are tiny next to one bin (0.195 m, 0.30 m/s)
    >>> abs(m.range_error) < 0.01, abs(m.velocity_error) < 0.01
    (True, True)
    """
    results, used = [], set()
    for tgt in truth:
        best, best_d = None, float("inf")
        for i, det in enumerate(detections):
            if i in used:
                continue
            dr = (det.range - tgt.range) / max_range_error if math.isfinite(det.range) else 0.0
            dv = (det.velocity - tgt.velocity) / max_velocity_error
            d = math.hypot(dr, dv)
            if abs(dr) <= 1 and abs(dv) <= 1 and d < best_d:
                best, best_d = i, d
        if best is None:
            results.append(MatchResult(tgt, False))
            continue
        used.add(best)
        det = detections[best]
        rerr = det.range - tgt.range if math.isfinite(det.range) else float("nan")
        results.append(
            MatchResult(tgt, True, rerr, det.velocity - tgt.velocity, det.angle_deg - tgt.angle_deg, det.snr_db)
        )
    return results


def match_tracks(
    tracks: Sequence[Track], truth: Sequence[Target], max_range_error: float = 10.0, max_velocity_error: float = 3.0
) -> list[MatchResult]:
    """Match truth targets to confirmed tracks in (range, velocity), closest pair first.

    Each track is used once, so a missed target is not scored as found because another target's track is near it.
    """
    pairs = []
    for i, tgt in enumerate(truth):
        for j, tr in enumerate(tracks):
            dr, dv = (tr.range - tgt.range) / max_range_error, (tr.radial_velocity - tgt.velocity) / max_velocity_error
            if abs(dr) <= 1 and abs(dv) <= 1:
                pairs.append((math.hypot(dr, dv), i, j))
    results, used = [MatchResult(tgt, False) for tgt in truth], set()
    for _, i, j in sorted(pairs):
        if not results[i].matched and j not in used:
            used.add(j)
            tgt, tr = truth[i], tracks[j]
            errors = (tr.range - tgt.range, tr.radial_velocity - tgt.velocity, tr.angle_deg - tgt.angle_deg)
            results[i] = MatchResult(tgt, True, *errors)
    return results


def summarize(errors: Sequence[float]) -> dict:
    """Mean (bias), standard deviation and RMS of a list of errors, ignoring NaN."""
    e = np.asarray([x for x in errors if not math.isnan(x)], dtype=float)
    if e.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "rms": float("nan")}
    return {"n": int(e.size), "mean": float(e.mean()), "std": float(e.std()), "rms": float(np.sqrt(np.mean(e**2)))}


def report(results_per_frame: Sequence[Sequence[MatchResult]], label: str = "", explain: bool = True) -> str:
    """Text table of detection rate plus range / velocity / angle error stats per target label.

    Every column carries its unit in the header, and by default a three-line legend
    below the table says what ``Pd``, ``bias`` and ``rms`` mean (``explain=False``
    leaves it out, e.g. when printing many tables in a row).

    Truth is evaluated at mid-frame (``target.at(wf.dwell_time / 2)``) because
    the range and Doppler FFTs average echoes over the whole dwell, matching the
    target's state at the middle of the frame.

    Examples
    --------
    >>> import radarbench as rb
    >>> wf = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6,
    ...                idle_time=10e-6, sample_rate=10e6, n_samples=256, n_chirps=128)
    >>> tgt = rb.Target(range=20.0, velocity=3.0, snr_db=20, label="walker")
    >>> dets = rb.RadarPipeline(wf).process(rb.simulate_frame(wf, [tgt], rng=0)).detections
    >>> scores = rb.match_detections(dets, [tgt.at(wf.dwell_time / 2)])
    >>> print(rb.report([scores]))  # doctest: +ELLIPSIS
    target            Pd  range bias (m)  range rms (m)  vel bias (m/s)  vel rms (m/s)  ang rms (deg)
    walker          1.00 ...
    Pd   = detection rate (fraction of frames in which the target was found)
    bias = mean error (measured minus truth: systematic offset)
    rms  = root-mean-square error (typical error size, including scatter)
    """
    by_label: dict[str, list[MatchResult]] = {}
    for frame in results_per_frame:
        for m in frame:
            by_label.setdefault(m.truth.label or f"target@{m.truth.range:.0f}m", []).append(m)
    lines = [f"{label}".strip()] if label else []
    lines.append(
        f"{'target':<14}{'Pd':>6}{'range bias (m)':>16}{'range rms (m)':>15}"
        f"{'vel bias (m/s)':>16}{'vel rms (m/s)':>15}{'ang rms (deg)':>15}"
    )
    for name, ms in by_label.items():
        pd = sum(m.matched for m in ms) / len(ms)
        r = summarize([m.range_error for m in ms])
        v = summarize([m.velocity_error for m in ms])
        a = summarize([m.angle_error_deg for m in ms])
        if pd == 0:
            lines.append(f"{name:<14}{pd:>6.2f}   (never detected)")
            continue
        if r["n"] == 0:  # detected, but the radar has no range (CW)
            lines.append(
                f"{name:<14}{pd:>6.2f}{'n/a':>16}{'n/a':>15}{v['mean']:>16.2f}{v['rms']:>15.2f}{a['rms']:>15.2f}"
            )
            continue
        lines.append(
            f"{name:<14}{pd:>6.2f}{r['mean']:>16.2f}{r['rms']:>15.2f}"
            f"{v['mean']:>16.2f}{v['rms']:>15.2f}{a['rms']:>15.2f}"
        )
    if explain:
        lines.extend(
            [
                "Pd   = detection rate (fraction of frames in which the target was found)",
                "bias = mean error (measured minus truth: systematic offset)",
                "rms  = root-mean-square error (typical error size, including scatter)",
            ]
        )
    return "\n".join(lines)
