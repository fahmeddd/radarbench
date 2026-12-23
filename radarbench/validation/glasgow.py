"""University of Glasgow "Radar signatures of human activities" (Fioranelli et al.
2019, DOI 10.5525/gla.researchdata.848): micro-Doppler of everyday activities.

First principles
----------------
**What the data are.** A 5.8 GHz FMCW radar (400 MHz sweep, 1 ms chirps, 128
complex samples per chirp, so 1000 chirps per second) watched people in a lab,
a common room, care-home rooms and a community centre do six things, one at a
time: walk back and forth, sit down, stand up, bend to pick something up,
drink from a cup, and (in the lab only) fall forwards onto a mattress. Each
``.dat`` file is one take: a text file, one value per line. The first four
lines are the carrier frequency (Hz), chirp duration (ms), samples per chirp
and bandwidth (Hz); then the complex samples ``I+Qi``, chirp after chirp.
The samples are raw unsigned ADC counts (around 2048), so their mean is removed
first. File names are ``KPxxAyyRz``: activity K (= yy), person xx, repeat z.

**From samples to micro-Doppler.**

1. *Range.* An FFT over the 128 samples of a chirp splits the echo by distance
   (range resolution ``c / 2B`` = 0.375 m). People are 1.5-15 m away: bins 4-40.
2. *Remove what does not move.* Walls and furniture give the same echo every
   chirp; subtracting each range bin's mean over the take removes them (a
   zero-velocity notch).
3. *Add the person's range bins* (coherently) into one slow-time signal, then a
   short-time FFT (RadarBench :func:`radarbench.microdoppler.spectrogram`) shows
   velocity vs time: 128-chirp windows = 0.128 s, velocity bins
   ``lambda / (2 x 0.128 s)`` = 0.20 m/s, unambiguous to +/- ``lambda PRF / 4`` = 12.9 m/s.

Walking takes last 10 s, the others 5 s. So the duration of a take cannot give
the answer away, every take is cut to the 5 s with the most moving energy.

**Truth.** The dataset gives the activity label of every take, but no
measurement of how fast anyone moved: there is no velocity truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from ..microdoppler import extract_features, spectrogram
from ..processing import remove_static_clutter
from ._metrics import confusion_matrix, per_class_scores

ACTIVITIES = ("walking", "sitting down", "standing up", "picking up", "drinking", "falling")
C = 299_792_458.0


def parse_name(name: str) -> dict | None:
    """``{"activity": 0..5, "person": int, "repeat": int}`` from a file name, or None if
    it does not follow ``KPxxAyyRz.dat``, if the leading K disagrees with Ayy, or if it
    is a copy (``" - Copy"``, ``" (2)"``)."""
    import re

    m = re.fullmatch(r"([1-6])P(\d+)A0?([1-6])R0?(\d+)\.dat", name)
    if not m:
        return None
    k, p, a, r = (int(g) for g in m.groups())
    if k != a:
        return None
    return {"activity": a - 1, "person": p, "repeat": r}


def list_files(root) -> list[dict]:
    """Every usable take under ``root`` (the folder holding the 7 sub-dataset folders).

    Each entry: ``path``, ``subset`` (folder name), ``subset_index`` (1..7, from the
    folder's leading digit), ``activity``, ``person`` (string ``"<subset>:P<xx>"``:
    person numbers restart in most sub-datasets), ``repeat``. Files with
    inconsistent names or exact-copy names are skipped (see :func:`parse_name`).
    """
    out = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir():
            continue
        try:
            si = int(d.name.split()[0])
        except ValueError:
            continue
        for f in sorted(d.glob("*.dat")):
            info = parse_name(f.name)
            if info is None:
                continue
            out.append(
                {
                    "path": f,
                    "subset": d.name,
                    "subset_index": si,
                    "activity": info["activity"],
                    "person": f"{si}:P{info['person']:02d}",
                    "repeat": info["repeat"],
                }
            )
    return out


def read_dat(path) -> tuple[dict, np.ndarray]:
    """Read one take: ``(header, chirps)`` with ``chirps`` (n_chirps, n_samples) complex64.

    Header keys: ``fc`` (Hz), ``chirp_s``, ``n_samples``, ``bandwidth`` (Hz).
    """
    with open(path, "rb") as f:
        s = f.read().decode("ascii")
    lines = s.split("\n", 4)
    fc, tc_ms, ns, bw = (float(x) for x in lines[:4])
    body = lines[4].replace("i", "").replace("+", " ").replace("-", " -")
    v = np.array(body.split(), dtype=float)
    n = int(ns)
    x = (v[0::2] + 1j * v[1::2]).astype(np.complex64)
    x = x[: len(x) // n * n].reshape(-1, n)
    return {"fc": fc, "chirp_s": tc_ms * 1e-3, "n_samples": n, "bandwidth": bw}, x


def slow_time_signal(chirps: np.ndarray, bins: tuple[int, int] = (4, 40)) -> np.ndarray:
    """Range FFT, static-clutter removal per range bin, coherent sum of ``bins`` (start, stop).

    The radar mixes to ``tx * conj(rx)``: a target moving away adds phase from chirp to chirp. The
    conjugate gives the phase :func:`radarbench.microdoppler.spectrogram` expects (moving away = falling
    phase), so positive velocities mean moving away."""
    x = chirps - chirps.mean()
    rp = np.fft.fft(x * np.hanning(x.shape[1]), axis=1)[:, bins[0] : bins[1]]
    rp = remove_static_clutter(rp, axis=0)
    return np.conj(rp.sum(axis=1))


def best_window(x: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` consecutive samples with the most energy (all of ``x`` if shorter)."""
    if len(x) <= n:
        return x
    e = np.cumsum(np.concatenate([[0.0], np.abs(x) ** 2]))
    s = int(np.argmax(e[n:] - e[:-n]))
    return x[s : s + n]


def take_spectrogram(header: dict, chirps: np.ndarray, seconds: float = 5.0, window_len: int = 128, hop: int = 16):
    """RadarBench spectrogram of a take (the ``seconds`` with the most motion)."""
    pri = header["chirp_s"]
    lam = C / header["fc"]
    x = best_window(slow_time_signal(chirps), int(round(seconds / pri)))
    return spectrogram(x, pri, lam, window_len=window_len, hop=hop, n_fft=2 * window_len)


def body_velocity_track(spec) -> np.ndarray:
    """Torso (body) velocity per spectrogram frame: the power-weighted mean velocity of
    the strongest 10 dB of each frame (m/s, positive = moving away)."""
    p = spec.power
    mask = p >= p.max(axis=1, keepdims=True) / 10
    w = np.where(mask, p, 0)
    return (w * spec.velocities[None, :]).sum(1) / np.maximum(w.sum(1), 1e-30)


def feature_table(files: Sequence[dict], seconds: float = 5.0) -> dict:
    """Features and body-velocity summaries of every take.

    Returns ``X`` (n, 11; :data:`radarbench.microdoppler.FEATURE_NAMES`), ``y``
    (activity), ``person``, ``subset``, ``speed_median`` and ``speed_p95``
    (|body velocity| over the frames, m/s).
    """
    X, y, person, subset, med, p95 = [], [], [], [], [], []
    for f in files:
        hdr, ch = read_dat(f["path"])
        spec = take_spectrogram(hdr, ch, seconds)
        X.append(extract_features(spec))
        v = np.abs(body_velocity_track(spec))
        med.append(float(np.median(v)))
        p95.append(float(np.percentile(v, 95)))
        y.append(f["activity"])
        person.append(f["person"])
        subset.append(f["subset_index"])
    return {
        "X": np.array(X),
        "y": np.array(y, int),
        "person": np.array(person),
        "subset": np.array(subset, int),
        "speed_median": np.array(med),
        "speed_p95": np.array(p95),
    }


def _fit(X, y, kind, seed, n_classes):
    from ..ml import MLDataset, train_numpy_classifier

    rng = np.random.default_rng(seed)
    counts = np.bincount(y, minlength=n_classes)
    n = int(np.median(counts[counts > 0]))
    sel = np.concatenate(
        [rng.choice(np.flatnonzero(y == c), n, replace=counts[c] < n) for c in range(n_classes) if counts[c]]
    )
    ds = MLDataset(X[sel], y[sel], np.full((len(sel), 1, 6), np.nan), np.zeros(len(sel), int), ACTIVITIES, "features")
    return train_numpy_classifier(ds, kind)


def person_disjoint_cv(X, y, person, kind: str = "softmax", n_folds: int = 5, seed: int = 0) -> dict:
    """k-fold cross-validation where every person is in exactly one fold (never in
    both training and test). Training folds are class-balanced by resampling."""
    X, y, person = np.asarray(X, float), np.asarray(y, int), np.asarray(person)
    people = np.random.default_rng(seed).permutation(np.unique(person))
    fold_of = {p: i % n_folds for i, p in enumerate(people)}
    folds = np.array([fold_of[p] for p in person])
    pred = np.full(len(y), -1)
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        model = _fit(X[tr], y[tr], kind, seed + f, len(ACTIVITIES))
        pred[te] = model.predict(X[te])
    cm = confusion_matrix(y, pred, len(ACTIVITIES))
    return {"confusion": cm, "scores": per_class_scores(cm, ACTIVITIES), "pred": pred}


def held_out_test(X, y, train_mask, test_mask, kind: str = "softmax", seed: int = 0) -> dict:
    """Train on ``train_mask`` takes, test on ``test_mask`` takes (e.g. another location)."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    model = _fit(X[train_mask], y[train_mask], kind, seed, len(ACTIVITIES))
    pred = model.predict(X[test_mask])
    cm = confusion_matrix(y[test_mask], pred, len(ACTIVITIES))
    return {"confusion": cm, "scores": per_class_scores(cm, ACTIVITIES), "pred": pred}


def majority_baseline(y_train, y_test) -> dict:
    """Always answer the most common training activity."""
    k = len(ACTIVITIES)
    major = int(np.bincount(y_train, minlength=k).argmax())
    cm = confusion_matrix(y_test, np.full(len(y_test), major), k)
    return {"class": ACTIVITIES[major], "scores": per_class_scores(cm, ACTIVITIES)}
