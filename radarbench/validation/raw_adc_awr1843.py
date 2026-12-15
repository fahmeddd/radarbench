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
for the others (see :data:`CONVENTIONS`): the label x axis is positive to the *left* (so RadarBench's
azimuth, positive to the right, is ``atan2(-px, py)``), labels run 2 frames (67 ms) behind the radar
frames, and the radar's Doppler sign needs no flip.

Scoring
-------
For each labelled frame, the highest-SNR detection within a gate around the truth (range and angle)
is taken as the radar's answer. Each frame has 14-20 detections (other objects, clutter, several
echoes from one object), so a detection can land in the gate by luck: :func:`score` also reports
that **chance level**, by pairing each frame with the label from 7 s earlier.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 30.0
#: Measured on the pedestrian sequence 2019_04_09_pms1000, then held fixed for every other sequence.
CONVENTIONS = {"frame_offset": 2, "x_sign": -1, "doppler_sign": +1}
RANGE_RATE_HALF_WINDOW = 7  # frames either side for the truth range rate
CLASSES = {0: "person", 2: "car", 3: "motorbike", 5: "bus", 7: "truck", 80: "cyclist"}


def waveform():
    """The AWR1843 configuration from the dataset's ``config.py``: 77 GHz start, 21 MHz/us slope,
    60 us chirps, 128 complex samples at 4 MS/s (672 MHz sampled sweep, 22.3 cm range bins, 28.6 m
    maximum range), 255 loops of 2 transmitters (unambiguous speed +/- 8.08 m/s)."""
    import radarbench as rb
    base = rb.FMCW(fc=77e9, bandwidth=21e12 * 60e-6, chirp_duration=60e-6, sample_rate=4e6, n_samples=128,
                   n_chirps=510, n_rx=4)
    return rb.TDMMIMO(base=base, n_tx=2)


def read_frame(path) -> np.ndarray:
    """One ``.mat`` frame as RadarBench's raw layout (receiver, chirp, sample), chirps interleaved
    tx0, tx1, tx0, tx1, ... as in TDM-MIMO."""
    from scipy.io import loadmat
    a = loadmat(path)["adcData"]                       # (samples, loops, rx, tx)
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
            out[int(f.stem)] = [(int(r[0]), int(r[1]), float(r[2]), float(r[3])) for r in rows]
    return out


@dataclass
class ChainResult:
    """Per radar-frame output: detections as (range, velocity, angle, snr) and confirmed tracks as
    (range, radial velocity, angle, age)."""
    detections: dict
    tracks: dict


def run_chain(seq_dir, track: bool = True, max_frames: int | None = None) -> ChainResult:
    """Run RadarBench's standard pipeline (default settings) and, optionally, its default tracker."""
    import radarbench as rb
    wf = waveform()
    pipe = rb.RadarPipeline(wf)
    trk = rb.Tracker(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1) if track else None
    files = sorted(Path(seq_dir, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[:max_frames]
    dets, tracks = {}, {}
    for f in files:
        k = int(f.stem)
        res = pipe.process(read_frame(f))
        dets[k] = np.array([(d.range, d.velocity, d.angle_deg, d.snr_db) for d in res.detections]).reshape(-1, 4)
        if trk is not None:
            tr = trk.update(res.detections, k / FPS)
            tracks[k] = np.array([(t.range, t.radial_velocity, t.angle_deg, t.age) for t in tr]).reshape(-1, 4)
    return ChainResult(dets, tracks)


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


def _pick(cands: np.ndarray, r: float, az: float, gate_r: float, gate_a: float, by: int):
    """The candidate row inside the gate with the largest value in column ``by`` (SNR or age)."""
    if cands is None or not len(cands):
        return None
    g = (np.abs(cands[:, 0] - r) < gate_r) & (np.abs(cands[:, 2] - az) < gate_a)
    if not g.any():
        return None
    return cands[g][np.argmax(cands[g][:, by])]


def score(per_frame: dict, labels: dict, *, kind: str = "detections", gate_r: float = 1.0, gate_a: float = 8.0,
          conventions: dict | None = None, shift: int = 0, moving: float = 0.5) -> dict:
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
        "kind": kind, "frames": len(a), "found": float(found.mean()),
        "range_error_median": float(np.median(got_r[found] - true_r[found])) if found.any() else np.nan,
        "angle_error_median": float(np.median(got_az[found] - true_az[found])) if found.any() else np.nan,
        "angle_error_mad": float(np.median(np.abs(got_az[found] - true_az[found] - np.median(got_az[found] - true_az[found]))))
        if found.any() else np.nan,
        "moving_frames": int(mv.sum()),
        "velocity_error_median": float(np.median(dv)) if len(dv) else np.nan,
        "velocity_error_mad": float(np.median(np.abs(dv - np.median(dv)))) if len(dv) else np.nan,
        "velocity_off_by_2": float(np.mean(np.abs(dv) > 2.0)) if len(dv) else np.nan,
        "velocity_sign_agrees": float(np.mean(np.sign(got_v[mv]) == np.sign(true_v[mv]))) if len(dv) else np.nan,
        "fraction_moving": float(np.nanmean(np.abs(true_v) > moving)),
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
    agree = {sv: score(per_frame, labels, gate_r=1.5, gate_a=15.0,
                       conventions={"frame_offset": off, "x_sign": xs, "doppler_sign": sv})["velocity_sign_agrees"]
             for sv in (1, -1)}
    return {"frame_offset": off, "x_sign": xs, "doppler_sign": max(agree, key=agree.get)}
