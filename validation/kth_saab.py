"""KTH/SAAB 77 GHz FMCW recordings (Karlsson, Jansson & Hamalainen 2022):
micro-Doppler spectrograms, body velocity and classification on real data.

First principles
----------------
**What the data are.** A 77 GHz FMCW radar with a mechanically scanned antenna
(18 deg sector, 10 scans per second, pulse repetition frequency 17 kHz) watched
people walking and running, flying birds (gulls, a heron, a pigeon, a raven),
six small multirotor aircraft, and a fixed corner reflector. Each time the beam
swept over the object the recording kept one *segment*: the complex echo in 5
neighbouring range cells (about 0.94 m each) for 256 consecutive sweeps (15 ms).
The object sits in the centre cell. One row of the file is one recording
session: many segments, 0.1 s apart (one per scan), plus the range and time of
each segment.

**Doppler from 256 sweeps.** The echo of one range cell, sampled once per sweep,
rotates in phase by ``4 pi v T / lambda`` per sweep when the object moves at
radial velocity ``v``. An FFT over the 256 sweeps turns that rotation into a
velocity spectrum: resolution ``lambda / (2 N T)`` = 0.13 m/s (N = 256,
T = 1/17 kHz, lambda = 3.9 mm), unambiguous over +/- ``lambda / (4 T)`` = +/- 16.5 m/s.
Faster parts (rotor blade tips at tens of m/s) wrap around: they *alias* and
spread over the whole velocity axis, which is itself a fingerprint.

**Micro-Doppler in 15 ms.** A short-time FFT (spectrogram) over the 256 sweeps
shows how the velocity content changes inside the segment. 15 ms is far shorter
than a wing beat (100-300 ms) or a stride (about 1 s), so wing and limb
*cadence* cannot be measured from one segment; blade flashes (a few ms apart)
can. :func:`track_features` therefore also averages the features of
consecutive segments of one object (1 s of scans).

**Truth for velocity.** The dataset gives no Doppler truth. Two independent
references exist: the corner reflector, when fixed, does not move (truth 0 m/s;
three of its 19 recordings were made with the reflector moving), and the
range of each segment changes over time, so a straight-line fit of range vs
time over about 1 s gives the radial velocity (coarse: the range is quantised
to the 0.94 m cell size, which limits this truth to roughly 0.3 m/s).

**Labels -> classes.** ``human_walk``/``human_run`` -> person; every bird
species -> bird; the six aircraft (``D1``..``D6``) -> small multirotor;
``CR`` -> corner reflector.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from radarbench.microdoppler import FEATURE_NAMES as MD_FEATURES
from radarbench.microdoppler import extract_features, spectrogram

from ._metrics import confusion_matrix, error_stats, per_class_scores

FC = 77e9
PRF = 17e3
PRI = 1.0 / PRF
WAVELENGTH = 299_792_458.0 / FC
N_CELLS, N_SWEEPS = 5, 256
CENTRE_CELL = 2
RANGE_CELL_M = 0.943

#: Classes in reporting order (people and birds first).
CLASSES = ("person", "bird", "multirotor", "corner reflector")


def label_to_class(label: str) -> int:
    """Map the dataset's label string to a :data:`CLASSES` index."""
    s = label.strip().lower()
    if s.startswith("human"):
        return 0
    if s.startswith("d") and s[1:].isdigit():
        return 2
    if s == "cr":
        return 3
    return 1  # seagull, pigeon, raven, black-headed gull, heron, mixed gulls


def load(path, rows: Sequence[int] | None = None) -> list[dict]:
    """Read the ``.mat`` file into a list of recordings (one per row).

    Each recording: ``label`` (str), ``cls`` (index into :data:`CLASSES`), ``row``,
    ``data`` (n_segments, 1280) complex64, ``range`` (m), ``time`` (s), ``split``
    (the dataset's 1/2/3 train/val/test flag, assigned per segment), ``edge`` (bool).
    """
    import scipy.io as sio

    cell = sio.loadmat(str(path))["data"]
    rows = range(cell.shape[0]) if rows is None else rows
    out = []
    for i in rows:
        label = str(cell[i, 0].ravel()[0])
        out.append(
            {
                "label": label,
                "cls": label_to_class(label),
                "row": int(i),
                "data": np.ascontiguousarray(cell[i, 1].T.astype(np.complex64)),
                "range": cell[i, 2].ravel().astype(float),
                "time": cell[i, 3].ravel().astype(float),
                "split": cell[i, 4].ravel().astype(int),
                "edge": cell[i, 5].ravel().astype(bool),
            }
        )
    del cell
    return out


def slow_time(segment: np.ndarray, cell: int = CENTRE_CELL) -> np.ndarray:
    """The 256-sweep slow-time signal of one range cell (first 256 samples = first cell)."""
    return np.asarray(segment).reshape(N_CELLS, N_SWEEPS)[cell]


def body_velocity(x: np.ndarray, n_fft: int = 1024, sign: float = 1.0) -> float:
    """Radial velocity of the strongest scatterer (m/s, positive = receding).

    Hann-windowed, zero-padded FFT over the sweeps; the peak's Doppler frequency
    ``fd`` gives ``v = -fd lambda / 2`` (the convention of
    :func:`radarbench.microdoppler.spectrogram`) times ``sign`` (the data's own
    phase convention, measured by :func:`doppler_sign`).
    """
    w = np.hanning(len(x))
    s = np.abs(np.fft.fftshift(np.fft.fft(x * w, n_fft))) ** 2
    k = int(np.argmax(s))
    # parabolic interpolation of the peak on log power
    if 0 < k < n_fft - 1:
        a, b, c = np.log(s[k - 1 : k + 2] + 1e-30)
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    else:
        d = 0.0
    fd = (k + d - n_fft // 2) / (n_fft * PRI)
    return float(sign * -fd * WAVELENGTH / 2)


def segment_spectrogram(segment: np.ndarray, cell: int = CENTRE_CELL, window_len: int = 64, hop: int = 8):
    """RadarBench spectrogram of one segment (default 64-sweep windows: 3.8 ms, 0.52 m/s bins).

    The velocity axis is as recorded: multiply it by :func:`doppler_sign` before reading a direction from it."""
    return spectrogram(slow_time(segment, cell), PRI, WAVELENGTH, window_len=window_len, hop=hop)


def segment_features(segment: np.ndarray, cell: int = CENTRE_CELL, window_len: int = 64, hop: int = 8) -> np.ndarray:
    """RadarBench's 11 micro-Doppler features (:data:`radarbench.microdoppler.FEATURE_NAMES`) of one segment."""
    return extract_features(segment_spectrogram(segment, cell, window_len, hop))


def split_tracks(rec: dict, max_gap_s: float = 0.5, max_jump_m: float = 2.5) -> np.ndarray:
    """Track index per segment: a new track starts after a time gap or a range jump
    (a recording can hold several passes or several objects)."""
    dt = np.diff(rec["time"])
    dr = np.abs(np.diff(rec["range"]))
    new = np.concatenate([[True], (dt > max_gap_s) | (dt <= 0) | (dr > max_jump_m)])
    return np.cumsum(new) - 1


def range_rate_truth(rec: dict, half_window_s: float = 0.6, min_points: int = 8) -> np.ndarray:
    """Radial velocity from the range history (m/s, positive = receding), NaN where too few points.

    Least-squares line through (time, range) of the same track within
    ``+/- half_window_s``; its slope is the range rate.
    """
    t, r = rec["time"], rec["range"]
    trk = split_tracks(rec)
    out = np.full(len(t), np.nan)
    for i in range(len(t)):
        m = (trk == trk[i]) & (np.abs(t - t[i]) <= half_window_s)
        if m.sum() >= min_points and np.ptp(t[m]) > half_window_s:
            out[i] = np.polyfit(t[m], r[m], 1)[0]
    return out


def doppler_sign(v_doppler, v_range_rate, min_speed: float = 1.0) -> float:
    """+1 if the data follow RadarBench's phase convention, -1 if conjugated.

    Uses segments with a clearly moving object (``|range rate| > min_speed``):
    the sign whose Doppler agrees with the range rate more often wins.
    """
    a, b = np.asarray(v_doppler, float), np.asarray(v_range_rate, float)
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > min_speed)
    if not m.any():
        return 1.0
    return 1.0 if np.mean(np.sign(a[m]) == np.sign(b[m])) >= 0.5 else -1.0


def recording_table(recs: list[dict], max_segments: int | None = None, rng=0) -> dict:
    """Features, body velocity and range-rate truth for every segment.

    ``max_segments`` (per recording) subsamples long recordings evenly (keeps
    tests fast). Returns arrays: ``X`` (n, 11), ``y``, ``group`` (recording row),
    ``track``, ``v_body`` (data convention, see :func:`doppler_sign`),
    ``v_truth`` (range rate), ``range``, ``time``, ``split``, ``edge``.
    """
    X, y, grp, trk, vb, vt, rg, tm, sp, ed = ([] for _ in range(10))
    for rec in recs:
        n = len(rec["time"])
        sel = np.arange(n)
        if max_segments is not None and n > max_segments:
            sel = np.unique(np.linspace(0, n - 1, max_segments).round().astype(int))
        truth = range_rate_truth(rec)
        tracks = split_tracks(rec)
        for i in sel:
            seg = rec["data"][i]
            X.append(segment_features(seg))
            vb.append(body_velocity(slow_time(seg)))
        y.append(np.full(len(sel), rec["cls"]))
        grp.append(np.full(len(sel), rec["row"]))
        trk.append(tracks[sel] + 10_000 * rec["row"])
        for lst, key in ((rg, "range"), (tm, "time"), (sp, "split"), (ed, "edge")):
            lst.append(rec[key][sel])
        vt.append(truth[sel])
    cat = np.concatenate
    return {
        "X": np.array(X),
        "y": cat(y),
        "group": cat(grp),
        "track": cat(trk),
        "v_body": np.array(vb),
        "v_truth": cat(vt),
        "range": cat(rg),
        "time": cat(tm),
        "split": cat(sp),
        "edge": cat(ed),
    }


def track_features(table: dict, n_segments: int = 10) -> dict:
    """Average segment features over runs of ``n_segments`` consecutive segments of
    one track (about 1 s of scans) and add their spread. Returns the same keys
    (``X`` has 22 columns: means then standard deviations)."""
    X, y, grp, vb, vt = [], [], [], [], []
    for t in np.unique(table["track"]):
        idx = np.flatnonzero(table["track"] == t)
        for s in range(0, len(idx) - n_segments + 1, n_segments):
            j = idx[s : s + n_segments]
            f = table["X"][j]
            X.append(np.concatenate([f.mean(0), f.std(0)]))
            y.append(table["y"][j[0]])
            grp.append(table["group"][j[0]])
            vb.append(np.median(table["v_body"][j]))
            vt.append(np.nanmedian(table["v_truth"][j]) if np.isfinite(table["v_truth"][j]).any() else np.nan)
    return {
        "X": np.array(X).reshape(-1, 2 * len(MD_FEATURES)),
        "y": np.array(y, int),
        "group": np.array(grp, int),
        "v_body": np.array(vb),
        "v_truth": np.array(vt),
    }


def grouped_folds(y, group, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold index per sample such that every recording lies in exactly one fold
    (no recording in both training and test) and each class's recordings are
    spread over the folds (round-robin after a seeded shuffle)."""
    rng = np.random.default_rng(seed)
    fold_of = {}
    for c in np.unique(y):
        gs = np.unique(group[y == c])
        gs = rng.permutation(gs)
        for i, g in enumerate(gs):
            fold_of[int(g)] = i % n_folds
    return np.array([fold_of[int(g)] for g in group])


def cross_validate(
    X,
    y,
    group,
    kind: str = "softmax",
    n_folds: int = 5,
    seed: int = 0,
    class_names: Sequence[str] = CLASSES,
    balance: bool = True,
) -> dict:
    """Grouped k-fold cross-validation with RadarBench's NumPy classifiers.

    Every sample is predicted by a model trained on other recordings only.
    ``balance`` resamples each class in the training folds to the median class
    count. Returns the pooled confusion matrix, per-class scores, and per-recording
    majority-vote accuracy.
    """
    from radarbench.ml import MLDataset, train_numpy_classifier

    X, y, group = np.asarray(X, float), np.asarray(y, int), np.asarray(group, int)
    ok = np.all(np.isfinite(X), axis=1)
    X, y, group = X[ok], y[ok], group[ok]
    folds = grouped_folds(y, group, n_folds, seed)
    pred = np.full(len(y), -1)
    rng = np.random.default_rng(seed)
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        if not te.any():
            continue
        Xt, yt = X[tr], y[tr]
        if balance:
            counts = np.bincount(yt, minlength=len(class_names))
            n = int(np.median(counts[counts > 0]))
            sel = np.concatenate(
                [
                    rng.choice(np.flatnonzero(yt == c), n, replace=counts[c] < n)
                    for c in range(len(class_names))
                    if counts[c]
                ]
            )
            Xt, yt = Xt[sel], yt[sel]
        ds = MLDataset(Xt, yt, np.full((len(yt), 1, 6), np.nan), np.zeros(len(yt), int), tuple(class_names), "features")
        model = train_numpy_classifier(ds, kind)
        pred[te] = model.predict(X[te])
    cm = confusion_matrix(y, pred, len(class_names))
    votes = {}
    for g in np.unique(group):
        m = group == g
        votes[int(g)] = (int(y[m][0]), int(np.bincount(pred[m], minlength=len(class_names)).argmax()))
    vt = np.array(list(votes.values()))
    cm_rec = confusion_matrix(vt[:, 0], vt[:, 1], len(class_names))
    return {
        "confusion": cm,
        "scores": per_class_scores(cm, class_names),
        "pred": pred,
        "y": y,
        "recording_confusion": cm_rec,
        "recording_scores": per_class_scores(cm_rec, class_names),
        "n_dropped_nonfinite": int((~ok).sum()),
    }


def velocity_report(table: dict, sign: float, min_speed: float = 0.0) -> dict:
    """Body Doppler velocity vs truth: per class vs the range-rate fit, and the
    corner reflector vs 0 m/s. Velocities aliased beyond +/-16.5 m/s cannot be told apart."""
    vb = sign * table["v_body"]
    out = {}
    for c, name in enumerate(CLASSES):
        m = (table["y"] == c) & np.isfinite(table["v_truth"]) & (np.abs(table["v_truth"]) >= min_speed)
        out[name] = error_stats(vb[m] - table["v_truth"][m])
    # Three corner-reflector recordings were made with the reflector moving (range
    # changes by ~100 m at ~7 m/s); only segments whose range history says
    # "not moving" are scored against 0 m/s.
    cr = (table["y"] == 3) & np.isfinite(table["v_truth"]) & (np.abs(table["v_truth"]) < 0.2)
    out["corner reflector (static) vs 0 m/s"] = error_stats(vb[cr])
    out["v_unambiguous"] = WAVELENGTH / (4 * PRI)
    out["doppler_resolution"] = WAVELENGTH / (2 * N_SWEEPS * PRI)
    out["range_cell"] = RANGE_CELL_M
    return out


__all__ = [
    "CLASSES",
    "load",
    "slow_time",
    "body_velocity",
    "segment_spectrogram",
    "segment_features",
    "split_tracks",
    "range_rate_truth",
    "doppler_sign",
    "recording_table",
    "track_features",
    "grouped_folds",
    "cross_validate",
    "velocity_report",
    "label_to_class",
]
