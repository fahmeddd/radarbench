"""The full processing chain on real raw ADC data: a 77 GHz TI AWR1843 car radar (Gao et al.).

What this checks, and why it matters
------------------------------------
The other real-data checks start from data that someone else already processed (point clouds,
range cells cut out around a target). This one starts from the radar's raw samples, exactly what a
TI board writes, and runs RadarBench's *standard* chain on them: range and Doppler FFTs, static-
clutter removal, CFAR, peak grouping, angle finding and the tracker. It is the first test of that
chain against an independent truth on a real radar.

The data
--------
"Raw ADC data of 77 GHz mmWave radar for automotive object detection" (Xiangyu Gao, Guanbin Xing,
Sumit Roy, Hui Liu; University of Washington; IEEE DataPort, doi:10.21227/xm40-jx59; code and
format at github.com/Xiangyu-Gao/Raw_ADC_radar_dataset_for_automotive_object_detection, MIT). A TI
AWR1843 board, two transmitters taking turns (TDM-MIMO) and four receivers: an 8-element virtual
array. Each frame file holds ``adcData`` with shape (128 samples, 255 chirp loops, 4 receivers,
2 transmitters), 30 frames per second.

The truth is independent of the radar. Per the authors (Gao et al., "RAMP-CNN", IEEE Sensors J.
2021), object positions come from the synchronised camera (object detection plus depth estimation),
corrected by hand. Single-camera depth is coarse, so treat range truth as good to a few tenths of a
metre; the camera judges direction (angle) better. There are no velocity labels: the truth radial
velocity here is the rate at which the labelled range changes (a least-squares line through
+/- 7 frames, about 0.47 s), which is independent of the radar's Doppler but noisy.

Three conventions the dataset does not state are *measured* on one sequence and then held fixed
for the others (see :data:`CONVENTIONS`): labels run 2 frames (67 ms) behind the radar frames, the radar's
Doppler sign needs no flip, and the label x axis is positive to the right, as RadarBench's azimuth is.

Until 22 December 2026 :func:`waveform` listed the antennas from left to right, while the board, as mounted in these
recordings, has them from right to left (as in TI's own geometry and :mod:`radarbench.devices.ti_mmwave`). Every
azimuth from this module was therefore mirrored (positive meant left), and ``x_sign = -1`` mirrored the labels to
match. Both are corrected; see docs/validation.md, section 18. A sign saved from an older run must be flipped.

Scoring
-------
For each labelled frame, the highest-SNR detection within a gate around the truth (range and angle)
is taken as the radar's answer. Each frame has 14-20 detections (other objects, clutter, several
echoes from one object), so a detection can land in the gate by luck: :func:`score` also reports
that **chance level**, by pairing each frame with the label from 7 s earlier.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 30.0
#: Measured on the pedestrian sequence 2019_04_09_pms1000, then held fixed for every other sequence.
#: ``x_sign``: RadarBench's x over the label's x. +1: both are positive to the right.
CONVENTIONS = {"frame_offset": 2, "x_sign": +1, "doppler_sign": +1}
RANGE_RATE_HALF_WINDOW = 7  # frames either side for the truth range rate
#: Extended-object merging, sidelobe birth blanking and 5-of-6 confirmation, as chosen on
#: CARRADA (see ``carrada.ROBUST_TRACKING``) and applied here unchanged; use with
#: ``cluster={"uncertainty": "spread"}`` in :func:`run_chain`.
ROBUST_TRACKER = {"confirm_hits": 5, "confirm_window": 6, "merge_range": 5.0, "merge_velocity": 1.0, "sidelobe_db": 6.0}
CLASSES = {0: "person", 2: "car", 3: "motorbike", 5: "bus", 7: "truck", 80: "cyclist"}


def waveform():
    """The AWR1843 configuration from the dataset's ``config.py``: 77 GHz start, 21 MHz/us slope,
    60 us chirps, 128 complex samples at 4 MS/s (672 MHz sampled sweep, 22.3 cm range bins, 28.6 m
    maximum range), 255 loops of 2 transmitters (unambiguous speed +/- 8.08 m/s).

    The antennas run from right to left, seen from behind the radar: receiver n at ``-n`` and transmitter m at
    ``-4 m`` half wavelengths, so channel ``4 m + n`` is at ``-(4 m + n)``. With that, a positive azimuth is to the
    right. (:class:`radarbench.TDMMIMO` on its own numbers antennas from left to right.)"""
    from dataclasses import replace

    import radarbench as rb

    base = rb.FMCW(
        fc=77e9, bandwidth=21e12 * 60e-6, chirp_duration=60e-6, sample_rate=4e6, n_samples=128, n_chirps=510, n_rx=4
    )
    h = base.wavelength / 2
    return rb.TDMMIMO(
        base=replace(base, rx_positions=tuple((-n * h, 0.0) for n in range(4))),
        tx_positions=((0.0, 0.0), (-4 * h, 0.0)),
    )


def read_frame(path) -> np.ndarray:
    """One ``.mat`` frame as RadarBench's raw layout (receiver, chirp, sample), chirps interleaved
    tx0, tx1, tx0, tx1, ... as in TDM-MIMO."""
    from scipy.io import loadmat

    a = loadmat(path)["adcData"]  # (samples, loops, rx, tx)
    if a.shape != (128, 255, 4, 2):
        raise ValueError(f"{path}: adcData has shape {a.shape}, expected (128, 255, 4, 2)")
    return np.transpose(a, (2, 1, 3, 0)).reshape(4, 510, 128)


def sequences(root=None) -> list[Path]:
    """Sequence folders under ``<root>/gao_rawadc/Automotive/`` (root defaults to RADARBENCH_DATA_DIR)."""
    root = root if root is not None else os.environ.get("RADARBENCH_DATA_DIR")
    if not root:
        return []
    base = Path(root) / "gao_rawadc" / "Automotive"
    return sorted(p for p in base.glob("*") if (p / "radar_raw_frame").is_dir() and (p / "text_labels").is_dir())


def read_labels(seq_dir) -> dict[int, list[tuple[int, int, float, float]]]:
    """Labels per frame number: (track id, class id, px, py) per object, px/py in metres."""
    out = {}
    for f in Path(seq_dir, "text_labels").glob("*.csv"):
        rows = [ln.split(",") for ln in f.read_text().strip().splitlines() if ln.strip()]
        if rows:
            out[int(f.stem)] = [(int(float(r[0])), int(float(r[1])), float(r[2]), float(r[3])) for r in rows]
    return out


@dataclass
class ChainResult:
    """Per radar-frame output: detections as (range, velocity, angle, snr) and confirmed tracks as
    (range, radial velocity, angle, age)."""

    detections: dict
    tracks: dict


def run_chain(
    seq_dir,
    track: bool = True,
    max_frames: int | None = None,
    cluster: dict | None = None,
    settings=None,
    tracker: dict | None = None,
    max_range_std: float | None = None,
) -> ChainResult:
    """Run RadarBench's standard pipeline (default settings) and, optionally, its default tracker.

    ``cluster`` (keyword arguments for :func:`radarbench.cluster_detections`, ``{}`` for its
    defaults) merges each object's detections before they reach the tracker; the detections
    returned are then the merged ones. ``settings`` is an optional ``PipelineSettings``.
    ``tracker``: extra :class:`radarbench.Tracker` keyword arguments (e.g. :data:`ROBUST_TRACKER`), or a
    ready tracker object with ``update(detections, t)`` (e.g. a
    :class:`radarbench.tracking_stonesoup.StoneSoupTracker`), used as it is; ``"gnn"`` makes a
    :class:`radarbench.tracking_gnn.GNNTracker` (the port of Stone Soup's GNN tracker) with the comparison
    settings of ``tracking_scores.gnn_factory("ti")``.
    ``max_range_std``: a detection whose ``range_std`` is larger than this (m) is given none, so the
    tracker uses its own ``range_std``. Kept for old scripts; no longer needed: before December 2026
    the pipeline modelled a TDM-MIMO range peak as an unwindowed one, whose 3-point interpolation error
    blew up (to ~1e12 m) for a peak exactly on a bin. Now every detection here gets a finite value
    (median ~2 cm, at most ~4 cm), so ``max_range_std=1.0`` changes nothing.
    """
    from dataclasses import replace

    import radarbench as rb

    if not track:
        trk = None
    elif isinstance(tracker, str):
        from .tracking_scores import tracker_factory

        make = tracker_factory("ti", tracker)
        trk = (
            make()
            if make is not None
            else rb.Tracker(**{"sigma_a": 2.0, "range_std": 0.1, "angle_std_deg": 1.0, "velocity_std": 0.1})
        )
    elif tracker is not None and not isinstance(tracker, dict):
        trk = tracker
    else:
        trk = rb.Tracker(
            **{"sigma_a": 2.0, "range_std": 0.1, "angle_std_deg": 1.0, "velocity_std": 0.1, **(tracker or {})}
        )
    files = sorted(Path(seq_dir, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[:max_frames]
    dets, tracks = {}, {}
    for k, raw in _pipeline_detections(files, settings):
        if max_range_std is not None:
            raw = [
                replace(d, range_std=None) if d.range_std is not None and d.range_std > max_range_std else d
                for d in raw
            ]
        found = raw if cluster is None else rb.cluster_detections(raw, **cluster)
        dets[k] = np.array([(d.range, d.velocity, d.angle_deg, d.snr_db) for d in found]).reshape(-1, 4)
        if trk is not None:
            tr = trk.update(found, k / FPS)
            tracks[k] = np.array([(t.range, t.radial_velocity, t.angle_deg, t.age) for t in tr]).reshape(-1, 4)
    return ChainResult(dets, tracks)


def _pipeline_detections(files, settings=None):
    """``(frame number, detections of the standard pipeline)`` per frame file, in order. Saved on disk
    and reused when ``RADARBENCH_CACHE_DIR`` is set (see :mod:`radarbench.validation._cache`)."""
    import radarbench as rb

    from ._cache import frame_detections

    pipe = rb.RadarPipeline(waveform(), settings)
    by_id = {int(f.stem): f for f in files}
    return frame_detections(
        "raw_adc_awr1843.run_chain",
        by_id.items(),
        lambda k: pipe.process(read_frame(by_id[k])).detections,
        params=settings,
        code=(_pipeline_detections, read_frame, waveform),
    )


def truth(labels: dict, x_sign: int = CONVENTIONS["x_sign"]) -> dict[int, tuple[float, float, float]]:
    """Truth per label frame for the first object: (range m, azimuth deg, radial velocity m/s)."""
    ks = sorted(labels)
    px = np.array([labels[k][0][2] for k in ks]) * x_sign
    py = np.array([labels[k][0][3] for k in ks])
    rng = np.hypot(px, py)
    az = np.degrees(np.arctan2(px, py))
    t = np.array(ks) / FPS
    rr = np.full(len(ks), np.nan)
    for i in range(len(ks)):
        m = np.abs(t - t[i]) <= RANGE_RATE_HALF_WINDOW / FPS
        if m.sum() >= RANGE_RATE_HALF_WINDOW + 1:
            rr[i] = np.polyfit(t[m], rng[m], 1)[0]
    return {k: (float(a), float(b), float(c)) for k, a, b, c in zip(ks, rng, az, rr)}


def track_counts(
    tracks: dict, labels: dict, *, gate_r: float = 1.5, gate_a: float = 10.0, conventions: dict | None = None
) -> dict:
    """How many confirmed tracks sit on the labelled object, and how many in all, per frame.

    One object should carry one track. Tracks inside the gate around the truth are
    counted as on the object; ``tracks_per_frame`` counts all confirmed tracks,
    which also follow other (unlabelled) things in the scene, so it is an upper
    bound on false tracks, not a count of them.
    """
    c = CONVENTIONS if conventions is None else conventions
    on, total = [], []
    for k, (r, az, _rr) in truth(labels, c["x_sign"]).items():
        t = tracks.get(k + c["frame_offset"])
        if t is None:
            continue
        g = (np.abs(t[:, 0] - r) < gate_r) & (np.abs(t[:, 2] - az) < gate_a) if len(t) else np.zeros(0, bool)
        on.append(int(g.sum()))
        total.append(len(t))
    on, total = np.array(on), np.array(total)
    return {
        "frames": len(on),
        "on_object_median": float(np.median(on)),
        "on_object_mean": float(on.mean()),
        "object_tracked": float(np.mean(on >= 1)),
        "exactly_one": float(np.mean(on == 1)),
        "tracks_per_frame": float(total.mean()),
    }


def _pick(cands: np.ndarray, r: float, az: float, gate_r: float, gate_a: float, by: int):
    """The candidate row inside the gate with the largest value in column ``by`` (SNR or age)."""
    if cands is None or not len(cands):
        return None
    g = (np.abs(cands[:, 0] - r) < gate_r) & (np.abs(cands[:, 2] - az) < gate_a)
    if not g.any():
        return None
    return cands[g][np.argmax(cands[g][:, by])]


def score(
    per_frame: dict,
    labels: dict,
    *,
    kind: str = "detections",
    gate_r: float = 1.0,
    gate_a: float = 8.0,
    conventions: dict | None = None,
    shift: int = 0,
    moving: float = 0.5,
) -> dict:
    """Errors of the radar's answer against the camera truth.

    ``kind`` is "detections" (highest-SNR detection in the gate) or "tracks" (longest-lived
    confirmed track in the gate). ``shift`` pairs each frame with the label ``shift`` label-frames
    later: used to measure the chance level. Velocity is scored on frames where the truth moves
    radially faster than ``moving`` m/s and slower than the radar's unambiguous limit.
    """
    c = dict(CONVENTIONS, **(conventions or {}))
    tr = truth(labels, c["x_sign"])
    keys = sorted(tr)
    by = 3  # SNR for detections, age for tracks: both in column 3
    rows = []
    for i, k in enumerate(keys):
        r, az, rr = tr[keys[(i + shift) % len(keys)]] if shift else tr[k]
        hit = _pick(per_frame.get(k + c["frame_offset"]), r, az, gate_r, gate_a, by)
        if hit is None:
            rows.append((r, az, rr, np.nan, np.nan, np.nan))
        else:
            rows.append((r, az, rr, hit[0], hit[2], c["doppler_sign"] * hit[1]))  # range, angle, velocity
    a = np.array(rows, dtype=float)
    true_r, true_az, true_v, got_r, got_az, got_v = a.T
    found = ~np.isnan(got_r)
    vmax = waveform().max_velocity
    mv = found & ~np.isnan(true_v) & (np.abs(true_v) > moving) & (np.abs(true_v) < 0.95 * vmax)
    dv = got_v[mv] - true_v[mv]
    return {
        "kind": kind,
        "frames": len(a),
        "found": float(found.mean()),
        "range_error_median": float(np.median(got_r[found] - true_r[found])) if found.any() else np.nan,
        "angle_error_median": float(np.median(got_az[found] - true_az[found])) if found.any() else np.nan,
        "angle_error_mad": float(
            np.median(np.abs(got_az[found] - true_az[found] - np.median(got_az[found] - true_az[found])))
        )
        if found.any()
        else np.nan,
        "moving_frames": int(mv.sum()),
        "velocity_error_median": float(np.median(dv)) if len(dv) else np.nan,
        "velocity_error_mad": float(np.median(np.abs(dv - np.median(dv)))) if len(dv) else np.nan,
        "velocity_off_by_2": float(np.mean(np.abs(dv) > 2.0)) if len(dv) else np.nan,
        "velocity_sign_agrees": float(np.mean(np.sign(got_v[mv]) == np.sign(true_v[mv]))) if len(dv) else np.nan,
        "fraction_moving": float(np.nanmean(np.abs(true_v) > moving)),
        "velocity_errors": [(k, float(e)) for k, e in zip(np.array(keys)[mv], dv)],  # (label frame, error) pairs
    }


def chance_level(per_frame: dict, labels: dict, **kw) -> float:
    """How often the gate catches *some* detection when paired with the wrong frame's label (7 s away)."""
    return score(per_frame, labels, shift=210, **kw)["found"]


def fit_conventions(per_frame: dict, labels: dict, offsets=range(-10, 11)) -> dict:
    """Find the label-time offset and x-axis sign that best line detections up with labels (most
    frames found, then smallest range scatter), then the Doppler sign that best agrees with the
    labelled range rate. Fit on one sequence only, then hold fixed for the others."""
    best = None
    for xs in (1, -1):
        for off in offsets:
            s = score(per_frame, labels, gate_r=1.5, gate_a=15.0, conventions={"frame_offset": off, "x_sign": xs})
            key = (s["found"], -abs(s["range_error_median"]))
            if best is None or key > best[0]:
                best = (key, off, xs)
    _, off, xs = best
    agree = {
        sv: score(
            per_frame,
            labels,
            gate_r=1.5,
            gate_a=15.0,
            conventions={"frame_offset": off, "x_sign": xs, "doppler_sign": sv},
        )["velocity_sign_agrees"]
        for sv in (1, -1)
    }
    return {"frame_offset": off, "x_sign": xs, "doppler_sign": max(agree, key=agree.get)}


ANGLE_METHODS = ("bartlett", "fft", "beamscan", "mvdr", "music", "iaa", "root_music", "esprit", "unitary_esprit")


def _per_detection(seq_dir, fn, calibration=None, max_frames: int | None = None) -> dict:
    """Run the standard pipeline and call ``fn(x, ctx)`` on every detection's channel vector ``x``.

    Returns, per frame, a list of dicts ``{"r": range, "p": power, **fn(x, ctx)}`` (one per detection).
    """
    import radarbench as rb

    rows: list = []

    def stage(x, ctx):
        _d, r = ctx.cell
        rows[-1].append({"r": float(ctx.range_axis[r]), "p": float(np.sum(np.abs(x) ** 2)), **fn(x, ctx)})
        return 0.0, 0.0

    pipe = rb.RadarPipeline(waveform(), rb.PipelineSettings(angle_method=stage, channel_calibration=calibration))
    files = sorted(Path(seq_dir, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[:max_frames]
    out = {}
    for f in files:
        rows.append([])
        pipe.process(read_frame(f))
        out[int(f.stem)] = rows[-1]
    return out


def _strongest_on_truth(per: dict, labels: dict, gate_r: float, shift: int = 0):
    """(detection row, camera azimuth) per labelled frame: the strongest detection near the labelled range."""
    c = CONVENTIONS
    n = 0
    for k, (r, az, _rr) in truth(labels, c["x_sign"]).items():
        rows = per.get(k + c["frame_offset"] + shift)
        if rows is None:
            continue
        n += 1
        cands = [row for row in rows if abs(row["r"] - r) < gate_r]
        yield (max(cands, key=lambda row: row["p"]) if cands else None), az


def fit_calibration(seq_dir, gate_r: float = 1.0, max_frames: int | None = None) -> np.ndarray:
    """Phase-only receive-channel calibration fitted on one sequence, with the camera's angle as reference.

    For every labelled frame the strongest detection within ``gate_r`` of the labelled range gives a
    channel vector, paired with the camera's azimuth; :func:`radarbench.estimate_calibration` fits
    one correction per channel to all of them. Apply it to *other* sequences to test it.
    """
    import radarbench as rb

    per = _per_detection(seq_dir, lambda x, ctx: {"x": x.copy()}, max_frames=max_frames)
    pairs = [(row["x"], az) for row, az in _strongest_on_truth(per, read_labels(seq_dir), gate_r) if row]
    X = np.array([p[0] for p in pairs])
    return rb.estimate_calibration(X, waveform(), np.array([p[1] for p in pairs]), amplitude=False)


def angle_method_errors(
    seq_dir,
    methods=ANGLE_METHODS,
    calibration=None,
    max_frames: int | None = None,
    gate_r: float = 1.0,
    gate_a: float = 8.0,
    shift: int = 0,
) -> dict:
    """Run several angle methods on *the same* detections and score each against the camera azimuth.

    For each labelled frame the strongest detection within ``gate_r`` of the labelled range is
    taken (the same one for every method), its angle estimated by each method and compared with the
    camera. Returns per method: ``found`` (fraction of labelled frames within ``gate_a``), ``median``
    and ``mad`` of the error inside the gate (degrees), and ``rms_all`` (every frame with a
    detection). ``shift`` pairs frames with labels that many frames away (210 = 7 s: chance level).
    """
    from radarbench.angle import angle_stage

    stages = {m: angle_stage(m) for m in methods}

    def angles(x, ctx):
        row = {}
        for m, f in stages.items():
            try:
                a = f(x, ctx)
                row[m] = float(a[0] if np.ndim(a) else a)
            except Exception:  # noqa: BLE001 - a method failing on one snapshot counts as a miss
                row[m] = float("nan")
        return row

    per = _per_detection(seq_dir, angles, calibration, max_frames)
    pairs = list(_strongest_on_truth(per, read_labels(seq_dir), gate_r, shift))
    res = {}
    for m in methods:
        e = np.array([row[m] - az for row, az in pairs if row is not None and np.isfinite(row[m])])
        inl = e[np.abs(e) < gate_a]
        med = float(np.median(inl)) if len(inl) else float("nan")
        res[m] = {
            "found": len(inl) / max(len(pairs), 1),
            "median": med,
            "mad": float(np.median(np.abs(inl - med))) if len(inl) else float("nan"),
            "rms_all": float(np.sqrt(np.mean(e**2))) if len(e) else float("nan"),
        }
    return res


def tracked_where_detected(
    per_frame_dets: dict,
    tracks: dict,
    labels: dict,
    *,
    gate_r: float = 1.5,
    gate_a: float = 10.0,
    chance_shift: int = 210,
    details: bool = False,
) -> dict:
    """Coverage and tracks per object over the frames where the *detector* saw the object.

    A tracker cannot follow what the detector does not report, so this scores the tracker alone:
    over the labelled frames with at least one detection inside the gate (range +-``gate_r``,
    angle +-``gate_a``), ``tracked`` = fraction with a confirmed track in the gate, and
    ``tracks_per_object`` = mean number of tracks in the gate over the frames that have one.
    ``tracked_chance``: the same coverage with each frame's tracks held against the truth
    ``chance_shift`` label frames (7 s) later (at most half the recording, so a short one is not shifted
    round to itself), over the same frames: what tracks unrelated to the object would score. NaN for a
    recording too short to shift (under two label frames). ``details=True`` adds ``"records"``: per
    scored frame (frame, seen, tracks on the object, chance hit), for bootstrap intervals.
    """
    c = CONVENTIONS
    n_on, vis, chance, keys = [], [], [], []
    tr_all = truth(labels, c["x_sign"])
    ks = sorted(tr_all)
    shift = min(chance_shift, len(ks) // 2)
    for i, (k, (r, az, _rr)) in enumerate(tr_all.items()):
        d, t = per_frame_dets.get(k + c["frame_offset"]), tracks.get(k + c["frame_offset"])
        if d is None or t is None:
            continue
        seen = bool(len(d) and np.any((np.abs(d[:, 0] - r) < gate_r) & (np.abs(d[:, 2] - az) < gate_a)))
        g = (np.abs(t[:, 0] - r) < gate_r) & (np.abs(t[:, 2] - az) < gate_a) if len(t) else np.zeros(0, bool)
        n_on.append(int(g.sum()))
        vis.append(seen)
        keys.append(k)
        r2, az2, _ = tr_all[ks[(i + shift) % len(ks)]]
        chance.append(
            shift > 0 and bool(len(t) and np.any((np.abs(t[:, 0] - r2) < gate_r) & (np.abs(t[:, 2] - az2) < gate_a)))
        )
    n, v, ch = np.array(n_on), np.array(vis, bool), np.array(chance, bool)
    out = {
        "frames": len(n),
        "visible": int(v.sum()),
        "tracked": float(np.mean(n[v] >= 1)) if v.any() else float("nan"),
        "tracked_chance": float(np.mean(ch[v])) if v.any() and shift > 0 else float("nan"),
        "tracked_all": float(np.mean(n >= 1)) if len(n) else float("nan"),
        "tracks_per_object": float(n[n >= 1].mean()) if (n >= 1).any() else float("nan"),
    }
    if details:
        out["records"] = list(zip(keys, vis, n_on, chance))
    return out


def track_gospa(tracks: dict, labels: dict, cutoff: float = 2.0) -> dict:
    """Mean per labelled frame of :func:`radarbench.tracking.gospa` (p = 1) between the camera's object
    position and ALL confirmed tracks (x, y in metres; cut-off ``cutoff``). Only one object is
    labelled, so tracks on other real things in the scene count as false here: compare trackers
    with it, do not read its false part as a false-track rate."""
    from radarbench.tracking import gospa

    c = CONVENTIONS
    acc = np.zeros(4)
    n = 0
    for k, (r, az, _rr) in truth(labels, c["x_sign"]).items():
        t = tracks.get(k + c["frame_offset"])
        if t is None:
            continue
        x = np.array([[r * math.sin(math.radians(az)), r * math.cos(math.radians(az))]])
        y = (
            np.column_stack([t[:, 0] * np.sin(np.radians(t[:, 2])), t[:, 0] * np.cos(np.radians(t[:, 2]))])
            if len(t)
            else np.zeros((0, 2))
        )
        g = gospa(y, x, c=cutoff, p=1.0)
        acc += (g["gospa"], g["localisation"], g["n_missed"], g["n_false"])
        n += 1
    m = acc / max(n, 1)
    return {"frames": n, "gospa": float(m[0]), "localisation": float(m[1]), "missed": float(m[2]), "false": float(m[3])}
