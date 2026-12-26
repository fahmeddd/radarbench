r"""Drone or not? Told from the Doppler picture of one object, averaged along its track.

A drone's blades spin fast and evenly; a bird's wings beat slowly and unevenly. Every moving part shifts the echo's
frequency by :math:`f_d = 2v/\lambda` (*v*: speed towards the radar, :math:`\lambda`: wavelength), so a picture of
speed against time shows the body as a steady line and the blades as short flashes on both sides of it.

The steps
---------
1. **One look**: a Doppler picture of 0.25 s of one object (:func:`doppler_picture`), in dB above a painted floor.
2. **Measure** it (:func:`look_features`): how far each band of speeds stands above the noise, how evenly it flashes,
   whether both sides of the body line agree, how steady the line is.
3. **Score** the look with boosted decision trees (:class:`DroneClassifier`), as log-odds
   :math:`\ln\frac{p}{1-p}`: above 0 means drone, near 0 means "cannot tell".
4. **Average** the scores of the last 12 looks of the track, about 2 s (:func:`track_scores`). Nothing from the
   future is used.

Train it on recordings of *your* radar, and add two kinds of altered copies. Weakened ones (:func:`weaken`): as a drone
flies away its blade flashes sink into the noise before its body does. And ones with fainter blades beside the same
body (:func:`fade_blades`), as seen in flight. A classifier that never saw either calls such echoes "not a drone".

.. warning::
   **The supplied models take visible background noise for a drone.** In their training pictures only drones had noise
   bright enough to see; birds, scenery and empty air were black behind the object. With 6 to 10 dB of visible noise
   added they call 76 to 97 % of birds, all scenery and 71 to 98 % of empty air a drone. Keep empty air black (see
   ``floor_db`` in :func:`doppler_picture`), check it on empty air from your radar first, or train on recordings whose
   noise looks the same for every kind of object.

Beta: tested on public recordings from one site and two days; faint drones in motion are not solved (docs/validation.md,
section 23). Needs LightGBM (``pip install radarbench[trees]``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Size of a picture: Doppler rows (first row = most negative speed) by time columns.
SIZE = 512
LOOKS = 12
_ROWS = 64
_WINDOW = 256
#: Bands of distance from the body line, in rows of 1/64 of the radar's Doppler span.
_BANDS = ((1, 3), (3, 5), (5, 8), (8, 12), (12, 17), (17, 24), (24, 31))
FEATURES = tuple(f"band{i}_{side}" for i in range(7) for side in ("weaker", "stronger")) + (
    "body_over_noise",
    "rows_above_noise",
    "flash_strength",
    "flash_second_harmonic",
    "flash_above_body",
    "flash_below_body",
    "flash_same_rate_both_sides",
    "body_edge_flash",
    "flash_spread",
    "flash_peaks",
    "strongest_far_rows",
    "strongest_far_rows_spread",
    "both_sides_correlation",
    "body_spread",
    "body_slow_spread",
    "body_speed_extent",
    "body_speed_steps",
    "body_over_mean",
)


def doppler_picture(signal, pri: float, floor_db: float, seconds: float = 0.25, depth: float = 50.0):
    """Doppler picture of one range cell: ``(512, 512)`` dB above ``floor_db``, cut off at 0 and at ``depth``.

    ``signal``: complex samples, one per sweep, ``pri`` seconds apart; the first ``seconds`` are used. A short
    Gaussian window (standard deviation 8 sweeps) slides along it one sweep at a time. ``floor_db`` is the power, in
    dB of ``abs(signal)**2``, that counts as 0. For the supplied models set it above the noise, so that empty air comes
    out black: they take visible noise for a drone. Rows run from ``-1/(2 pri)`` to ``+1/(2 pri)`` in Hz."""
    n = int(np.ceil(seconds / pri))
    if n < _WINDOW:
        raise ValueError(f"{seconds} s are only {n} sweeps; a picture needs at least {_WINDOW}")
    x = np.asarray(signal, np.complex128)[:n]
    if len(x) < n:
        raise ValueError(f"a look of {seconds} s needs {n} sweeps, got {len(x)}")
    window = np.exp(-0.5 * ((np.arange(_WINDOW) - (_WINDOW - 1) / 2) / 8.0) ** 2)
    starts = np.round(np.linspace(0, n - _WINDOW, SIZE)).astype(int)
    pieces = x[starts[:, None] + np.arange(_WINDOW)] * window
    power = np.abs(np.fft.fftshift(np.fft.fft(pieces, SIZE, axis=1), axes=1)).T ** 2 / np.sum(window) ** 2
    return np.clip(10 * np.log10(power + 1e-300) - floor_db, 0, depth)


def weaken(picture, db: float, noise):
    """The same object ``db`` dB fainter, as if farther away: ``noise`` is a Doppler picture of empty air from the
    same radar, added in power."""
    p = 10 ** ((np.asarray(picture, float) - db) / 10) + 10 ** (np.asarray(noise, float) / 10)
    return np.clip(10 * np.log10(p), 0, 50)


def fade_blades(picture, db: float, noise):
    """The same object with everything away from its body line ``db`` dB weaker, and the noise kept.

    In flight a drone's blades stand 3 to 8 dB lower beside an equally strong body than when it hovers (measured on
    two models). Training on such copies teaches that without recordings of drones in flight. Do it to birds and all
    other objects too, or the fading itself gives the answer away."""
    a = np.asarray(picture, float)
    body = int((10 ** (a / 10)).mean(1).argmax())
    away = np.abs((np.arange(SIZE) - body + SIZE // 2) % SIZE - SIZE // 2)
    keep = 10 ** (-np.interp(away, [20, 36], [0, db]) / 10)[:, None]
    p = 10 ** (a / 10) * keep + 10 ** (np.asarray(noise, float) / 10) * (1 - keep)
    return np.clip(10 * np.log10(p), 0, 50)


def _smooth(x, n: int):
    return np.convolve(np.pad(x, n // 2, "reflect"), np.ones(n) / n, "valid")


def _mend_slips(rows, sweeps_per_column: float, block: int):
    """Redraw the columns next to every ``block``-th sweep from their neighbours.

    Some radars slip in phase between blocks of sweeps, which paints lines that look like blade flashes. Where the
    slip falls is read from the rows far from zero. It is done to every picture, slip or not, so that the repair
    itself says nothing about the object."""
    edge = rows[np.r_[0:22, 42:64]].mean(0)
    edge = edge - _smooth(edge, 17)
    sweep = np.arange(SIZE) * sweeps_per_column
    half = block / 2

    def distance(phase):
        return np.abs((sweep - phase + half) % block - half)

    phase = int(np.argmax([edge[distance(p) <= 4].mean() for p in range(block)]))
    bad = distance(phase) <= 9
    good = np.flatnonzero(~bad)
    out = rows.copy()
    for r in out:
        r[bad] = np.interp(np.flatnonzero(bad), good, r[good])
    return out


def _flashing(x, dt: float, pri: float, block: int | None):
    """Strongest regular beat in ``x``: height over its surroundings (dB), its rate (Hz), height of twice that rate."""
    x = x - _smooth(x, 61)
    s = np.abs(np.fft.rfft(x * np.hanning(SIZE))) ** 2
    f = np.fft.rfftfreq(SIZE, dt)
    ok = (f > 25) & (f < min(700, 0.45 / dt))
    if block is not None:  # the slips' own rate and its multiples are not blades
        slip = 1 / (block * pri)
        ok &= ~(np.abs((f + slip / 2) % slip - slip / 2) < 2.5 / (SIZE * dt))
    if not ok.any():
        raise ValueError(
            "no flash rate can be told from the slips at this sweep time; use block=None if there are none"
        )
    z = np.where(ok, s / (np.median(s[ok]) + 1e-9), 0)
    j = int(z.argmax())
    last = SIZE // 2
    return 10 * np.log10(z[j] + 1e-3), f[j], 10 * np.log10(z[min(last, 2 * j)] + z[min(last, 2 * j + 1)] + 0.1)


def look_features(picture, pri: float, wavelength: float, seconds: float = 0.25, block: int | None = 64):
    """Measure one Doppler picture.

    Returns ``(features, speed, strength)``: the numbers named in :data:`FEATURES`, the body's speed towards the
    radar in m/s (its sign follows the picture's rows), and how far the body line stands above the noise in dB.

    ``block``: the radar's phase may slip every ``block`` sweeps (at least 32), and the columns there are redrawn;
    ``None`` leaves the picture alone. Use the same setting for training and use."""
    if block is not None and block < 32:
        raise ValueError("block must be at least 32 sweeps, or None")
    a = np.asarray(picture, np.float32)
    if a.shape != (SIZE, SIZE):
        raise ValueError(f"a picture is {SIZE} x {SIZE}, got {a.shape}")
    per_column = (int(np.ceil(seconds / pri)) - (_WINDOW - 1)) / SIZE
    dt = per_column * pri
    span = wavelength / (4 * pri)
    r = a[4::8] if block is None else _mend_slips(a[4::8], per_column, block)
    body = int((10 ** (r / 10)).mean(1).argmax())
    speed = (int(a.mean(1).argmax()) - 255.5) / 256 * span
    quiet = np.sort(r.mean(1))[:12].mean()
    q = np.roll(r, 31 - body, 0)  # body line on row 31
    mean = q.mean(1)
    sides = np.sort(np.c_[mean[32:63], mean[:31][::-1]], 1) - quiet
    bands = [sides[a_:b_, j].mean() for a_, b_ in _BANDS for j in (0, 1)]
    far = q[np.r_[0:24, 39:64]]
    flash, above, below = far.mean(0), q[39:63].mean(0), q[:24].mean(0)
    beat = _flashing(flash, dt, pri, block)
    beat_above, beat_below = _flashing(above, dt, pri, block), _flashing(below, dt, pri, block)
    near = _flashing(np.r_[q[27:30], q[34:37]].mean(0), dt, pri, block)
    line = q[29:34].max(0)
    top = np.sort(far, 0)[-6:].mean(0)
    path = np.array([part.mean(1).argmax() for part in np.array_split(a, 8, axis=1)]) * 2 * span / SIZE
    both = np.corrcoef(above, below)[0, 1] if above.std() > 0 and below.std() > 0 else 0.0
    out = [
        *bands,
        mean[31] - quiet,
        (mean - quiet > 6).sum(),
        beat[0],
        beat[2],
        beat_above[0],
        beat_below[0],
        abs(beat_above[1] - beat_below[1]) < 8,
        near[0],
        flash.std(),
        np.percentile(flash, 95) - np.median(flash),
        top.mean() - quiet,
        top.std(),
        both,
        line.std(),
        np.convolve(line, np.ones(9) / 9, "same").std(),
        np.ptp(path),
        np.abs(np.diff(path)).mean(),
        mean[31] - mean.mean(),
    ]
    return np.nan_to_num(np.array(out, np.float32)), float(speed), float(mean[31] - quiet)


def track_scores(scores, track, looks: int = LOOKS):
    """Average of the last ``looks`` scores of the same track, at every look. Looks of a track must follow each other
    in time order; a new value in ``track`` starts afresh."""
    scores, track = np.asarray(scores, float), np.asarray(track)
    out, start = np.empty(len(scores)), 0
    for i in range(len(scores)):
        if i and track[i] != track[i - 1]:
            start = i
        out[i] = scores[max(start, i - looks + 1) : i + 1].mean()
    return out


def fair_weights(is_drone, recording):
    """Weights under which drones and the rest count alike, and a recording counts by the square root of its length
    (many looks at one object are not many objects)."""
    y, rec = np.asarray(is_drone, bool), np.asarray(recording)
    w = np.zeros(len(y))
    for side in (True, False):
        for r in np.unique(rec[y == side]):
            k = (rec == r) & (y == side)
            w[k] = 1 / np.sqrt(k.sum())
        if (y == side).any():
            w[y == side] /= w[y == side].sum()
    return w / w.sum()


class DroneClassifier:
    """Boosted trees on :data:`FEATURES`; ``seeds`` of them are trained from different random starts and averaged.

    >>> clf = DroneClassifier().fit(features, is_drone, fair_weights(is_drone, recording))  # doctest: +SKIP
    >>> drone = track_scores(clf.score(new_features), track) > 0                            # doctest: +SKIP
    """

    def __init__(self, seeds: int = 3):
        self.seeds = seeds
        self.boosters: list = []

    def fit(self, features, is_drone, weights=None):
        import lightgbm as lgb

        x, y = np.asarray(features, np.float32), np.asarray(is_drone, int)
        w = np.ones(len(y)) if weights is None else np.asarray(weights, float) * len(y)
        settings = dict(
            objective="binary", num_leaves=12, learning_rate=0.04, min_child_samples=80, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.5, reg_lambda=8, verbose=-1,
        )  # fmt: skip
        self.boosters = [
            lgb.train({**settings, "seed": s}, lgb.Dataset(x, y, weight=w), num_boost_round=350)
            for s in range(self.seeds)
        ]
        return self

    def score(self, features):
        """Log-odds of each look: above 0 drone, below 0 not; within about 1 of 0 it cannot tell."""
        if not self.boosters:
            raise RuntimeError("fit or load the classifier first")
        x = np.asarray(features, np.float32)
        p = np.clip([b.predict(x) for b in self.boosters], 0.005, 0.995)
        return np.log(p / (1 - p)).mean(0)

    def save(self, folder) -> None:
        """One text file per random start: ``model_0.txt`` ..."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(self.boosters):
            b.save_model(str(folder / f"model_{i}.txt"))

    @classmethod
    def load(cls, folder):
        import lightgbm as lgb

        files = sorted(Path(folder).glob("model_*.txt"))
        if not files:
            raise FileNotFoundError(f"no model_*.txt in {folder}")
        out = cls(len(files))
        out.boosters = [lgb.Booster(model_file=str(f)) for f in files]
        return out
