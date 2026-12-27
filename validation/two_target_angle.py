"""Two objects closer together in angle than one beamwidth, on real radar data (TI AWR1843, Gao et al.).

What this checks, and why it matters
------------------------------------
A radar's array forms a beam about ``lambda / aperture`` radians wide. For the 8-element virtual
array of the AWR1843 (2 transmitters x 4 receivers, half-wavelength spacing) that is
``2 / 8 rad ~ 14 deg``. Two objects at the same range and speed that are less than a beamwidth
apart in angle land in the same range-Doppler cell, and an ordinary beam scan (Bartlett) sees ONE
broad peak between them. The "super-resolution" methods in :mod:`radarbench.angle` (MUSIC,
root-MUSIC, ESPRIT, unitary ESPRIT, IAA, maximum-likelihood refinement) claim to separate them.
This module tests that claim on recorded data with truth that does not come from the radar.

The data
--------
The multi-object sequences of the Gao et al. raw ADC release (IEEE DataPort doi:10.21227/xm40-jx59,
code MIT; see :mod:`validation.raw_adc_awr1843` for the reader and conventions):
``2019_05_09_mlms003`` (a crowd: people and cyclists), ``2019_05_29_pbms007`` (pedestrians and
cyclists) and ``2019_04_09_pms2000`` (two pedestrians). The truth is the camera labels.

Which frames count (:func:`close_pairs`): two labelled objects whose ranges differ by less than two
range bins (0.45 m), whose labelled range rates differ by less than 0.5 m/s, that are moving
(faster than 0.3 m/s; still objects sit in the zero-Doppler cells with the ground and walls), and
whose angles differ by 2 to 14 deg (less than one beamwidth).

How the angle snapshots are taken (:func:`pair_snapshots`): the strongest ``n_cells`` range-Doppler
cells inside the window spanned by the two truths (range +/- 0.35 m, speed +/- 0.6 m/s). A walking
person is not a point: arms, legs and torso move at different speeds, so each person spreads over
many Doppler cells, and the two people overlap. Each cell holds a different mix of the two, which is
what makes their covariance rank two. Range-Doppler processing alone does not separate them: summed
over those cells, the beam scan still shows one peak.

Two corrections, both fitted on data that is NOT scored
------------------------------------------------------
1. Channel phase shape (:func:`fit_channel_phase`). Each receive channel adds its own phase; here
   alternate channels differ by about +/-10 deg. That zigzag acts like a weak copy of every target
   at a mirrored angle, which a super-resolution method happily reports as the "second source". It
   is measured on single objects of a *different* recording (``2019_04_09_pms1000``), keeping only
   the part that is not a straight phase ramp (a ramp is just a pointing offset; see 2).
2. Camera-to-radar angle map (:func:`fit_truth_map`). The camera and radar do not point exactly the
   same way, and camera angles are compressed slightly; the map ``radar = b * camera + a`` is fitted
   per recording on *isolated* single objects (nothing else labelled within 1.5 m and 25 deg),
   never on the pairs being scored.

Scoring (:func:`resolved`, :func:`score`)
----------------------------------------
A frame is "resolved" when the method returns two angles, each within ``tol`` of a different truth
angle, and at least half the true separation apart (so two answers both sitting in the middle do
not count). Chance level: the same score against the truth pair moved by a random offset of up to
+/-20 deg (same separation), and against the truth pair of a frame far away in the list. Counts
come with Wilson 95% confidence intervals.

Limits: the camera labels are themselves only good to about 1.3-2 deg (median absolute error of
single isolated objects after the map), so even a perfect method cannot score 100%;
:func:`single_object_ceiling` estimates that ceiling.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from . import raw_adc_awr1843 as gao

#: The recordings with sub-beamwidth pairs, and the single-object recording used for the channel fit.
PAIR_SEQUENCES = ("2019_05_09_mlms003", "2019_05_29_pbms007", "2019_04_09_pms2000")
CALIBRATION_SEQUENCE = "2019_04_09_pms1000"

#: (name, keyword arguments of radarbench.angle.estimate_angles). "+ml" = ML refinement with split starts.
METHODS = (
    ("bartlett", dict(method="beamscan")),
    ("mvdr", dict(method="mvdr")),
    ("music", dict(method="music", smoothing=True)),
    ("root_music", dict(method="root_music", smoothing=True)),
    ("esprit", dict(method="esprit", smoothing=True)),
    ("unitary_esprit", dict(method="unitary_esprit", smoothing=True)),
    ("iaa", dict(method="iaa")),
    ("iaa+ml", dict(method="iaa", refine=True)),
    ("root_music+ml", dict(method="root_music", smoothing=True, refine=True)),
)


def _tracks(labels):
    """Per labelled object: {frame: (range m, azimuth deg)} in RadarBench's convention, and its class."""
    tr, cls = defaultdict(dict), {}
    xs = gao.CONVENTIONS["x_sign"]
    for k, objs in labels.items():
        for uid, c, px, py in objs:
            x = xs * px
            tr[uid][k] = (float(np.hypot(x, py)), float(np.degrees(np.arctan2(x, py))))
            cls[uid] = c
    return tr, cls


def _range_rate(track: dict, k: int, half: int = gao.RANGE_RATE_HALF_WINDOW) -> float:
    f = [kk for kk in range(k - half, k + half + 1) if kk in track]
    if len(f) < half + 1:
        return np.nan
    return float(np.polyfit(np.array(f) / gao.FPS, [track[kk][0] for kk in f], 1)[0])


def close_pairs(
    labels: dict,
    *,
    min_sep_deg: float = 2.0,
    max_sep_deg: float = 14.0,
    max_range_diff: float = 0.45,
    max_speed_diff: float = 0.5,
    min_speed: float = 0.3,
) -> list[dict]:
    """Labelled pairs that share a range-Doppler neighbourhood and are closer than a beamwidth in angle."""
    tr, cls = _tracks(labels)
    out = []
    for k in sorted(labels):
        uids = [o[0] for o in labels[k]]
        for i in range(len(uids)):
            for j in range(i + 1, len(uids)):
                (r1, a1), (r2, a2) = tr[uids[i]][k], tr[uids[j]][k]
                if not (min_sep_deg <= abs(a1 - a2) < max_sep_deg and abs(r1 - r2) < max_range_diff):
                    continue
                v1, v2 = _range_rate(tr[uids[i]], k), _range_rate(tr[uids[j]], k)
                if not (np.isfinite(v1) and np.isfinite(v2)) or abs(v1 - v2) > max_speed_diff:
                    continue
                if max(abs(v1), abs(v2)) < min_speed:
                    continue
                out.append(
                    dict(
                        frame=k,
                        uids=(uids[i], uids[j]),
                        classes=(cls[uids[i]], cls[uids[j]]),
                        range=(r1, r2),
                        az=(a1, a2),
                        v=(v1, v2),
                    )
                )
    return out


def isolated_objects(
    labels: dict, *, min_speed: float = 0.3, clear_range: float = 1.5, clear_deg: float = 25.0, step: int = 2
) -> list[dict]:
    """Moving objects with no other labelled object within ``clear_range`` m and ``clear_deg`` deg."""
    tr, _ = _tracks(labels)
    out = []
    for k in sorted(labels)[::step]:
        uids = [o[0] for o in labels[k]]
        for u in uids:
            r, a = tr[u][k]
            v = _range_rate(tr[u], k)
            if not np.isfinite(v) or abs(v) < min_speed:
                continue
            if all(abs(r - tr[w][k][0]) > clear_range or abs(a - tr[w][k][1]) > clear_deg for w in uids if w != u):
                out.append(dict(frame=k, uid=u, range=r, az=a, v=v))
    return out


def pair_snapshots(
    rd_cube, range_axis, velocity_axis, r_lo, r_hi, v_lo, v_hi, n_cells: int = 27, min_abs_velocity: float = 0.15
) -> np.ndarray:
    """The ``n_cells`` strongest range-Doppler cells inside a window, as ``(n_cells, n_channels)`` snapshots.

    ``n_cells=9`` with a window of one cell is the usual 3x3 neighbourhood; cells slower than
    ``min_abs_velocity`` are left out (they hold the static ground and walls).
    """
    rd = np.asarray(rd_cube)
    pw = np.sum(np.abs(rd) ** 2, axis=0)
    rm = (range_axis >= r_lo) & (range_axis <= r_hi)
    vm = (velocity_axis >= v_lo) & (velocity_axis <= v_hi) & (np.abs(velocity_axis) > min_abs_velocity)
    pw = np.where(vm[:, None] & rm[None, :], pw, 0.0)
    idx = np.argsort(pw.ravel())[::-1][:n_cells]
    idx = idx[pw.ravel()[idx] > 0]
    d, r = np.unravel_index(idx, pw.shape)
    return rd[:, d, r].T


def neighbourhood_snapshots(
    rd_cube, range_axis, velocity_axis, r_lo, r_hi, v_lo, v_hi, min_abs_velocity: float = 0.15
) -> np.ndarray:
    """The strongest cell inside the window and its 3x3 range-Doppler neighbours (as ``angle_stage`` uses)."""
    rd = np.asarray(rd_cube)
    pw = np.sum(np.abs(rd) ** 2, axis=0)
    rm = (range_axis >= r_lo) & (range_axis <= r_hi)
    vm = (velocity_axis >= v_lo) & (velocity_axis <= v_hi) & (np.abs(velocity_axis) > min_abs_velocity)
    pw = np.where(vm[:, None] & rm[None, :], pw, 0.0)
    d, r = np.unravel_index(int(np.argmax(pw)), pw.shape)
    n_d, n_r = pw.shape
    dd = [(d + k) % n_d for k in (-1, 0, 1)]
    rr = sorted({min(max(r + k, 0), n_r - 1) for k in (-1, 0, 1)})
    return rd[:, dd][:, :, rr].reshape(rd.shape[0], -1).T


def remove_phase_ramp(cal) -> np.ndarray:
    """Phase-only version of a channel calibration with its straight phase ramp removed.

    A phase that grows by the same step from one element of a uniform array to the next is exactly
    what a target at a slightly different angle produces, so a calibration fitted against camera
    angles also absorbs the camera's pointing offset. Removing the best-fit ramp keeps only the
    hardware's own channel-to-channel error (on the AWR1843: a zigzag between alternate channels);
    the pointing offset is left for :func:`fit_truth_map`, fitted per recording.
    Returns unit-magnitude factors, channel 0 = 1.
    """
    ph = np.unwrap(np.angle(np.asarray(cal)))
    n = np.arange(len(ph))
    out = np.exp(1j * (ph - np.polyval(np.polyfit(n, ph, 1), n)))
    return out / out[0]


def fit_channel_phase(snapshots, az_deg, wf) -> np.ndarray:
    """:func:`radarbench.estimate_calibration` (phase only, one known angle per snapshot), then
    :func:`remove_phase_ramp`."""
    from radarbench.calibration import estimate_calibration

    return remove_phase_ramp(
        estimate_calibration(np.atleast_2d(snapshots), wf, np.asarray(az_deg, float), amplitude=False)
    )


def fit_truth_map(radar_deg, camera_deg, outlier_deg: float = 6.0) -> tuple[float, float]:
    """``(b, a)`` of the straight line ``radar = b * camera + a``, ignoring gross outliers."""
    radar_deg, camera_deg = np.asarray(radar_deg, float), np.asarray(camera_deg, float)
    err = radar_deg - camera_deg
    ok = np.abs(err - np.median(err)) < outlier_deg
    b, a = np.polyfit(camera_deg[ok], radar_deg[ok], 1)
    return float(b), float(a)


def resolved(est, t1: float, t2: float, tol: float = 3.0) -> tuple[bool, float, float]:
    """``(ok, err_low, err_high)``: two answers, each within ``tol`` of its own truth (sorted pairing),
    at least half the true separation apart."""
    est = np.sort(np.asarray(est, dtype=float))
    if len(est) != 2:
        return False, np.nan, np.nan
    t = np.sort([t1, t2])
    err = est - t
    ok = bool(np.all(np.abs(err) <= tol) and (est[1] - est[0]) >= 0.5 * (t[1] - t[0]))
    return ok, float(err[0]), float(err[1])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% confidence interval of a proportion ``k / n``."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def _frames(seq_dir) -> dict[int, Path]:
    return {int(p.stem): p for p in Path(seq_dir, "radar_raw_frame").glob("*.mat")}


def _pipeline():
    import radarbench as rb

    wf = gao.waveform()
    return wf, rb.RadarPipeline(wf, rb.PipelineSettings(clutter="none"))


def calibration_from_sequence(seq_dir, max_frames: int | None = None) -> np.ndarray:
    """:func:`raw_adc_awr1843.fit_calibration` on one recording, then :func:`remove_phase_ramp`."""
    return remove_phase_ramp(gao.fit_calibration(seq_dir, max_frames=max_frames))


def collect(
    seq_dir,
    cal=None,
    *,
    n_cells: int = 27,
    neighbourhood: bool = False,
    max_pairs: int | None = None,
    single_step: int = 2,
) -> dict:
    """Process one recording: snapshots for every close pair, and single-object angles for the truth map.

    Pair snapshots are the ``n_cells`` strongest cells of the pair's window (:func:`pair_snapshots`),
    or with ``neighbourhood=True`` the strongest cell's 3x3 neighbourhood (:func:`neighbourhood_snapshots`).

    Returns ``{"pairs": [...], "snapshots": [...], "map": (b, a), "single": (radar, camera)}``.
    """
    from radarbench.angle import estimate_angles

    wf, pipe = _pipeline()
    cal = np.ones(wf.n_rx) if cal is None else np.asarray(cal)
    labels = gao.read_labels(seq_dir)
    files = _frames(seq_dir)
    off = gao.CONVENTIONS["frame_offset"]
    ra, va = pipe.range_axis, pipe.velocity_axis
    cache: dict[int, np.ndarray] = {}

    def rd(k):
        if k not in cache:
            cache.clear()
            cache[k] = pipe.process(gao.read_frame(files[k])).rd_cube * cal[:, None, None]
        return cache[k]

    pairs, snaps = [], []
    for p in close_pairs(labels)[:max_pairs]:
        k = p["frame"] + off
        if k not in files:
            continue
        r, v = p["range"], p["v"]
        win = (min(r) - 0.35, max(r) + 0.35, min(v) - 0.6, max(v) + 0.6)
        x = (
            neighbourhood_snapshots(rd(k), ra, va, *win)
            if neighbourhood
            else pair_snapshots(rd(k), ra, va, *win, n_cells=n_cells)
        )
        pairs.append(p)
        snaps.append(x)
    radar, camera = [], []
    for o in isolated_objects(labels, step=single_step):
        k = o["frame"] + off
        if k not in files:
            continue
        x = neighbourhood_snapshots(rd(k), ra, va, o["range"] - 0.5, o["range"] + 0.5, o["v"] - 0.6, o["v"] + 0.6)
        radar.append(estimate_angles(x, wf, 1, "root_music", forward_backward=True)[0])
        camera.append(o["az"])
    radar, camera = np.array(radar), np.array(camera)
    return {"pairs": pairs, "snapshots": snaps, "map": fit_truth_map(radar, camera), "single": (radar, camera)}


def score(collected: list[dict], methods=METHODS, tol: float = 3.0, seed: int = 0) -> dict:
    """Score every method on every pair. ``collected`` is a list of :func:`collect` results.

    Per method: ``n``, ``resolved`` (fraction), ``ci`` (Wilson 95%), ``err_median_abs`` (median
    |error| over both angles of the resolved frames), ``chance_offset`` (truth pair moved by a random
    offset of up to +/-20 deg) and ``chance_other_frame`` (truth pair of a frame far down the list).
    Also ``mdl_two_or_more``: how often the MDL source count says at least two.
    """
    from radarbench.angle import (
        covariance,
        default_subarray_size,
        estimate_angles,
        estimate_n_sources,
        spatial_smoothing,
    )

    wf = gao.waveform()
    rng = np.random.default_rng(seed)
    truths, xs = [], []
    for c in collected:
        b, a = c["map"]
        for p, x in zip(c["pairs"], c["snapshots"]):
            truths.append((b * p["az"][0] + a, b * p["az"][1] + a))
            xs.append(x)
    n = len(xs)
    offsets = rng.uniform(-20, 20, n)
    far = (np.arange(n) + n // 2) % n if n else np.arange(0)
    out = {"n": n, "separation_median": float(np.median([abs(t[0] - t[1]) for t in truths])) if n else np.nan}
    mdl = []
    for x in xs:
        cov = spatial_smoothing(covariance(x), default_subarray_size(wf.n_rx, 2))
        mdl.append(estimate_n_sources(cov, len(x)))
    out["mdl_two_or_more"] = float(np.mean(np.array(mdl) >= 2)) if n else np.nan
    for name, kw in methods:
        ok, errs, ch_off, ch_far = [], [], [], []
        for i, (x, (t1, t2)) in enumerate(zip(xs, truths)):
            try:
                est = estimate_angles(x, wf, 2, **kw)
            except (np.linalg.LinAlgError, ValueError):
                est = np.array([])
            g, e1, e2 = resolved(est, t1, t2, tol)
            ok.append(g)
            if g:
                errs += [e1, e2]
            ch_off.append(resolved(est, t1 + offsets[i], t2 + offsets[i], tol)[0])
            ch_far.append(resolved(est, *truths[far[i]], tol)[0])
        k = int(np.sum(ok))
        out[name] = {
            "n": n,
            "resolved": k / n if n else np.nan,
            "ci": wilson(k, n),
            "err_median_abs": float(np.median(np.abs(errs))) if errs else np.nan,
            "chance_offset": float(np.mean(ch_off)) if n else np.nan,
            "chance_other_frame": float(np.mean(ch_far)) if n else np.nan,
        }
    return out


def single_object_ceiling(collected: list[dict], tol: float = 3.0) -> float:
    """Fraction of isolated single objects whose radar angle is within ``tol`` of the mapped camera
    angle: how good the truth is. Its square is a rough ceiling for scoring a pair."""
    hits = []
    for c in collected:
        b, a = c["map"]
        radar, camera = c["single"]
        hits += list(np.abs(radar - (b * camera + a)) <= tol)
    return float(np.mean(hits)) if hits else np.nan
