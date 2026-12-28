# Adapted from Stone Soup (https://github.com/dstl/Stone-Soup), version 1.9.1,
# under the MIT License. Stone Soup's copyright notice and licence follow; the
# full text is also in THIRD_PARTY_LICENSES at the root of this repository.
#
# MIT License
#
# © Crown Copyright 2017-2026 Defence Science and Technology Laboratory UK
# © Crown Copyright 2018-2026 Defence Research and Development Canada / Recherche et développement pour la défense Canada
# © Copyright 2018-2026 University of Liverpool UK
# © Copyright 2020-2026 Fraunhofer FKIE
# © Copyright 2020-2026 John Hiles
# © Copyright 2020-2026 Riskaware Ltd
# © Copyright 2021-2026 Roke Manor Research Ltd UK
# © Copyright 2023-2026 Loughborough University UK
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Global nearest neighbour (GNN) tracker: a NumPy/SciPy port of Stone Soup's GNN pipeline.

This is the tracker that :class:`radarbench.tracking_stonesoup.StoneSoupTracker` builds with
``association="gnn", filter="ekf"``, rewritten without the ``stonesoup`` package so that it runs
with RadarBench's own dependencies (NumPy and SciPy). The algorithms are those of the Stone Soup
tracking framework, version 1.9.1 (https://github.com/dstl/Stone-Soup, MIT licence); the class or
function each step comes from is named next to it below. ``docs/validation.md`` (section 10) shows
that it gives the same tracks as Stone Soup on real data, frame by frame.

First principles
----------------
A radar reports *detections* (range, bearing, Doppler) every frame. A *track* is the tracker's
running estimate of one object: a state (position and velocity) and a covariance matrix that says
how unsure that estimate is. Each frame:

1. **Predict** (``ExtendedKalmanPredictor`` with ``CombinedLinearGaussianTransitionModel`` of two
   ``ConstantVelocity`` models). Move each track forward by the time step ``dt``, assuming constant
   velocity: ``x <- F x`` with ``F = [[1, dt], [0, 1]]`` per axis. The object may have accelerated, so
   the uncertainty grows: ``P <- F P F^T + Q``, with ``Q = sigma_a^2 [[dt^3/3, dt^2/2], [dt^2/2, dt]]``
   per axis (random acceleration of spread ``sigma_a``).
2. **Predict the measurement** (``ExtendedKalmanUpdater.predict_measurement`` with
   ``CartesianToBearingRangeRate2D``). Turn the predicted state into what the radar would measure:
   bearing ``atan2(side, boresight)``, range ``sqrt(b^2 + s^2)`` and range rate
   ``(b vb + s vs) / range``. These are curved (non-linear) functions of the state, so the *extended*
   Kalman filter replaces them by straight lines near the prediction: the Jacobian ``H`` (how much each
   measured quantity changes per unit change of each state component). Stone Soup computes ``H`` by
   finite differences (nudging each component a little and watching the output), and so does this
   port, with the same step sizes. The measurement is then expected near ``z_hat`` with spread
   ``S = H P H^T + R`` (``R``: the detection's own noise).
3. **Gate** (``DistanceHypothesiser`` with the ``Mahalanobis`` measure). For each track and detection,
   the Mahalanobis distance ``d = sqrt(y^T S^-1 y)`` with ``y = z - z_hat``: the miss in units of the
   expected spread. A detection with ``d >= missed_distance`` is not considered for that track at all.
   A *missed-detection* hypothesis ("this track was not seen") always exists with cost
   ``missed_distance``.
4. **Assign** (``GNNWith2DAssignment``). Global nearest neighbour: choose the one-to-one pairing of
   tracks to detections (or to "missed") with the smallest total distance. The costs go in a matrix
   with one row per track that has at least one detection in its gate, one column per detection and
   one "missed" column per such track (cost ``missed_distance`` on its own row, impossible elsewhere);
   SciPy's ``linear_sum_assignment`` solves it (without SciPy, RadarBench's own Hungarian solver finds
   the same optimum). Tracks with no detection in their gate are simply missed.
5. **Update** (``ExtendedKalmanUpdater.update``). Blend prediction and detection with the Kalman gain
   ``K = P H^T S^-1``: ``x <- x + K y``, ``P <- P - K S K^T``. A missed track keeps its prediction.
6. **Delete** (``UpdateTimeStepsDeleter``). A confirmed track ends once ``max_misses + 1`` frames
   (distinct time steps) pass without an update.
7. **Start new tracks** (``MultiMeasurementInitiator``). Detections that no confirmed track took go,
   with the same GNN, to the *held* (tentative) tracks; a held track becomes a confirmed track once it
   has ``min_points`` updates (its first detection counts as one), and is dropped after
   ``init_max_misses`` frames without one. Detections still unused start new held tracks
   (``_RadarInitiator``, as in :mod:`radarbench.tracking_stonesoup`: position from range and bearing,
   velocity along the line of sight from the Doppler, across it 0 +- ``cross_velocity_std``).

**Angles wrap.** A bearing of +179 deg and one of -179 deg are 2 deg apart, not 358. Stone Soup's
``Bearing`` type wraps every difference into [-pi, pi) with ``(a + pi) mod 2 pi - pi``
(``mod_bearing``); the port applies the same formula at the same places (the predicted bearing, the
finite-difference Jacobian, the Mahalanobis miss and the Kalman innovation).

**Time.** Stone Soup keeps time as a ``datetime``, i.e. whole microseconds; ``dt`` here is computed the
same way, so the two see the same time steps.

**Without angle** (``use_angle=False``, range-Doppler maps): one ``ConstantVelocity`` model in range,
state ``[range, range rate]``, measured directly (``LinearGaussian``), the gate with 2 degrees of freedom.

The returned tracks are :class:`GNNTrack` objects with the same fields as
:class:`radarbench.tracking_stonesoup.StoneSoupTrack` (``range``, ``radial_velocity``, ``angle_deg``,
``state`` = [x, y, vx, vy], ``cov``, ``age``), numbered in the same order, so the two trackers drop into
the same code. Only the GNN + EKF configuration is ported (not JPDA or the unscented filter). It needs
NumPy only; SciPy, when installed, solves the assignment exactly as Stone Soup does.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field, replace
from datetime import timedelta

import numpy as np

from .tracking import chi2_cdf, chi2_ppf

_US = timedelta(microseconds=1)


def solve_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-total-cost assignment of every row of ``cost`` (``inf`` = not allowed), as
    ``GNNWith2DAssignment`` does it: SciPy's ``linear_sum_assignment`` when SciPy is installed (Stone
    Soup's own choice). Without SciPy, RadarBench's NumPy Hungarian solver
    (:func:`radarbench.bench.assign_min_cost`'s fallback) on the same matrix with ``inf`` replaced by a
    cost larger than any allowed total: the same optimum (only exact ties may break differently)."""
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        from .bench import _hungarian

        finite = cost[np.isfinite(cost)]
        big = 1.0 + (cost.shape[0] + 1) * (float(np.abs(finite).max()) if finite.size else 1.0)
        pairs = _hungarian(np.where(np.isfinite(cost), cost, big))
        r = np.array([p[0] for p in pairs], int)
        c = np.array([p[1] for p in pairs], int)
        order = np.argsort(r)
        return r[order], c[order]
    return linear_sum_assignment(cost)


def mod_bearing(x):
    """Wrap an angle (radians; float or array) into [-pi, pi): Stone Soup's ``functions.mod_bearing``."""
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def time_us(t: float) -> int:
    """Time ``t`` (s) in whole microseconds, rounded as ``datetime + timedelta(seconds=t)`` rounds it
    (Stone Soup's timestamps)."""
    return timedelta(seconds=float(t)) // _US


# ------------------------------------------------------------------------------- models (Stone Soup)


def cv_matrices(dt: float, q: float, n_axes: int) -> tuple[np.ndarray, np.ndarray]:
    """Transition matrix ``F`` and process noise ``Q`` of ``n_axes`` stacked ``ConstantVelocity``
    models (``CombinedLinearGaussianTransitionModel``), state ``[p1, v1, p2, v2, ...]``; ``q`` is
    ``sigma_a**2`` (Stone Soup's ``noise_diff_coeff``)."""
    f1 = np.eye(2)
    f1[0, 1] = (dt**1) / math.factorial(1)
    a = abs(dt)
    q1 = np.array([[a**3 / 3, a**2 / 2], [a**2 / 2, a]])
    q1 *= q
    F = np.zeros((2 * n_axes, 2 * n_axes))
    Q = np.zeros((2 * n_axes, 2 * n_axes))
    for k in range(n_axes):
        F[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = f1
        Q[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = q1
    return F, Q


def bearing_range_rate(X: np.ndarray) -> np.ndarray:
    """``CartesianToBearingRangeRate2D.function`` on state columns ``X`` (4 x m, rows [boresight,
    its rate, side, its rate]; ``mapping=(0, 2)``, ``velocity_mapping=(1, 3)``, no sensor offset):
    rows [bearing (wrapped), range, range rate]."""
    X = np.asarray(X, float)
    b, s, vb, vs = X[0], X[2], X[1], X[3]
    rho = np.sqrt(b**2 + s**2)
    phi = np.arctan2(s, b)
    rr = (b * vb + s * vs) / np.sqrt(b * b + s * s)
    return np.vstack([mod_bearing(0.0 + phi), rho, rr])


def numeric_jacobian(x: np.ndarray) -> np.ndarray:
    """Jacobian of :func:`bearing_range_rate` at state ``x`` (length 4) by forward differences, exactly
    as Stone Soup's ``functions.jacobian``: step ``1e8 * spacing(x_i)``, at least ``1e-8``; the
    bearing difference is wrapped (``Bearing`` subtraction)."""
    x = np.asarray(x, float).ravel()
    n = len(x)
    delta = 1e8 * np.spacing(x)
    delta[delta < 1e-8] = 1e-8
    X = np.tile(x[:, None], n + 1) + np.eye(n, n + 1) * delta[:, np.newaxis]
    F = bearing_range_rate(X)
    d = F[:, :n] - F[:, -1:]
    d[0] = mod_bearing(d[0])
    return d / delta


def analytic_jacobian(x: np.ndarray) -> np.ndarray:
    """The exact Jacobian of :func:`bearing_range_rate` (for checking the finite differences):
    rows d(bearing), d(range), d(range rate) by [b, vb, s, vs]."""
    b, vb, s, vs = np.asarray(x, float).ravel()
    r2 = b * b + s * s
    r = math.sqrt(r2)
    rr = (b * vb + s * vs) / r
    return np.array(
        [
            [-s / r2, 0.0, b / r2, 0.0],
            [b / r, 0.0, s / r, 0.0],
            [(vb - rr * b / r) / r, b / r, (vs - rr * s / r) / r, s / r],
        ]
    )


# ------------------------------------------------------------------------------------- tracks


@dataclass
class GNNTrack:
    """A confirmed track, with the same fields as :class:`radarbench.tracking_stonesoup.StoneSoupTrack`.

    ``state`` is [x, y, vx, vy] (m, m/s; x to the side, y along boresight) for tracks with angle and
    NaN without; ``range``, ``radial_velocity`` (m/s, positive = receding) and ``angle_deg`` as in
    :class:`radarbench.Track`. ``age`` counts the track's states (one per frame since its first
    detection). ``source`` is the internal track.
    """

    id: int
    range: float
    radial_velocity: float
    angle_deg: float
    state: np.ndarray
    cov: np.ndarray
    age: int
    confirmed: bool = True
    kind: str = "xy"
    source: object = field(default=None, repr=False)
    wraps: int = 0  # with v_max: how often the last speed read had wrapped round (0 = as read)


class _Track:
    """Internal track: the last state, what the deleter and initiator need from the history, and its
    birth (time in microseconds, index of the detection that started it)."""

    __slots__ = (
        "x",
        "P",
        "t",
        "n_states",
        "n_updates",
        "tail",
        "birth",
        "first_x",
        "det",
        "confirmed",
        "uid",
        "score",
        "power_db",
        "guess",
        "misfit",
        "wraps",
    )
    _next_uid = 0

    def __init__(self, x, P, t, birth):
        _Track._next_uid += 1
        self.uid = _Track._next_uid
        self.x, self.P, self.t = x, P, t
        self.n_states = self.n_updates = 1  # the first state is a GaussianStateUpdate
        self.tail = [t]  # timestamps from the last update on
        self.birth, self.first_x = birth, tuple(float(v) for v in x)
        self.det, self.confirmed = birth[1], False
        self.score, self.power_db = 0.0, float("nan")  # used only by the opt-in confirmation test
        self.guess, self.misfit, self.wraps = 0, 0.0, 0  # used only with v_max: see GNNTracker._settle

    def append(self, x, P, t, det):
        """Add a state (``det`` = detection index for an update, None for a prediction)."""
        self.x, self.P, self.t, self.det = x, P, t, det
        self.n_states += 1
        if det is None:
            self.tail.append(t)
        else:
            self.n_updates += 1
            self.tail = [t]

    def stale(self, steps: int) -> bool:
        """``UpdateTimeStepsDeleter.check_for_deletion``: walking back from the newest state, more than
        ``steps`` distinct timestamps before reaching an update."""
        seen = set()
        for t in reversed(self.tail):
            seen.add(t)
            if len(seen) > steps:
                return True
        return False


def _angle_if(detection, wraps: int) -> float:
    """The detection's azimuth (deg) if its speed has wrapped ``wraps`` times; the usual one if nothing else is known."""
    others = detection.wrapped_angles_deg
    return ((detection.angle_deg, *others)[wraps % (len(others) + 1)]) if others else detection.angle_deg


class GNNTracker:
    """Stone Soup's GNN tracker (``GNNWith2DAssignment``, EKF, ``MultiMeasurementInitiator``,
    ``UpdateTimeStepsDeleter``) without Stone Soup, with :class:`radarbench.Tracker`'s ``update``
    interface.

    ``update(detections, t)`` takes a list of :class:`radarbench.Detection` and a time in seconds and
    returns the confirmed tracks as :class:`GNNTrack`. It reproduces
    :class:`radarbench.tracking_stonesoup.StoneSoupTracker` with ``association="gnn", filter="ekf"`` when
    given the same settings; the parameter names are the same, but **the defaults differ**:
    ``GNNTracker()`` uses the configuration verified against Stone Soup on the TI AWR1843 recordings
    (``sigma_a=2``, ``range_std=0.1``, ``angle_std_deg=1``, ``velocity_std=0.1``, ``min_points=5``;
    ``tracking_scores.gnn_factory("ti")``), while ``StoneSoupTracker()`` defaults to ``range_std=1.0``,
    ``angle_std_deg=1.5``, ``velocity_std=0.3``, ``min_points=3``. The equivalence harness always passes
    explicit settings to both. This is RadarBench's **default tracker**. The noise values are only used
    for detections that do not carry their own uncertainties.

    * ``sigma_a`` (m/s^2): random acceleration of the constant-velocity model.
    * ``range_std`` (m), ``angle_std_deg``, ``velocity_std`` (m/s): measurement noise, used when a
      detection does not carry its own.
    * ``gate``: chi-square gate for 3 measured components; ``missed_distance`` is the Mahalanobis
      distance with the same probability for the number of components measured.
    * ``min_points``: updates (the first detection counts) before a held track is confirmed.
    * ``init_max_misses``: frames without an update after which a held track is dropped.
    * ``max_misses``: a confirmed track ends after ``max_misses + 1`` frames without an update.
    * ``cross_velocity_std`` (m/s): starting spread of the velocity across the line of sight.
    * ``use_angle``: False for range-Doppler data (state [range, range rate]); ``"auto"`` decides once,
      at the first frame with a usable detection (with angle if any detection in that frame has one), and
      keeps that choice for the rest of the run. Detections without
      range (CW Doppler radars) cannot be tracked by this tracker; use ``make_tracker("radarbench")``.

    **Opt-in, not part of the Stone Soup port** (all off by default; with them off the tracker is the
    verified port, bit for bit): ``confirm_score`` / ``delete_score`` (Wald's test on Blackman and Popoli's
    track score, kept with ``pd`` and ``clutter_density``: a held track is confirmed only when it has
    ``min_points`` updates *and* this score, and dropped when its score falls below ``delete_score``) and
    ``part_range`` / ``part_db`` (a held track within ``part_range`` m of a confirmed or promotable track whose
    echo is ``part_db`` dB stronger is not confirmed; only with angle, it does nothing for range-Doppler
    data). **The part rule can lose a real object that stands beside a stronger one**: see the warning under
    ``part_range`` in :class:`radarbench.Tracker`. Here, on the TI tuning recordings, objects with a labelled
    neighbour under 1 m away had their own track in 344 of 516 object-frames instead of 470.
    See docs/validation.md section 14 (reported, not claimed).

    **Objects faster than the radar can tell** (beta, off by default, not part of the port): ``v_max`` is the radar's
    speed limit (``waveform.max_velocity``). A radar reads speed from how far the echo's phase turns between two
    pulses. Beyond half a turn, forwards looks like backwards: at a limit of 8 m/s, 9 m/s away reads as 7 m/s closer,
    and 7 m/s closer reads the same. One reading cannot decide. The range can: it really does grow. So with ``v_max``

    * speeds are compared the way angles are, going round: a track takes the reading nearest to its own speed;
    * a new detection starts one held track for each speed it could mean, up to ``max_speed`` (default three times
      ``v_max``). Each predicts another range for the next frame. The one whose prediction holds is confirmed, once it
      fits clearly better than the others. A speed other than the one read needs two updates more than ``min_points``.

    The price is up to twice as many false tracks in dense clutter: more guesses fit noise by luck more often.

    ``GNNTrack.wraps`` says how often the last reading had wrapped. If the radar's transmitters take turns, the angle of a
    wrapped echo is wrong too, because the pipeline undid the motion with the speed as read. Run the pipeline with
    ``PipelineSettings(wrapped_angles=True)`` and the tracker takes the angle that goes with the speed.
    """

    def __init__(
        self,
        sigma_a: float = 2.0,
        range_std: float = 0.1,
        angle_std_deg: float = 1.0,
        velocity_std: float = 0.1,
        *,
        association: str = "gnn",
        filter: str = "ekf",
        use_angle: bool = True,
        gate: float = 11.34,
        min_points: int = 5,
        init_max_misses: int = 2,
        max_misses: int = 3,
        cross_velocity_std: float = 15.0,
        confirm_score: float | None = None,
        delete_score: float | None = None,
        part_range: float | None = None,
        part_db: float = 6.0,
        pd: float = 0.9,
        clutter_density: float = 1e-3,
        v_max: float | None = None,
        max_speed: float | None = None,
    ):
        if v_max is not None and not (math.isfinite(v_max) and v_max > 0):
            raise ValueError("v_max is the radar's speed limit in m/s, for example waveform.max_velocity")
        if max_speed is not None and (v_max is None or max_speed < v_max):
            raise ValueError("max_speed goes with v_max and must not be below it")
        if v_max and any(x is not None for x in (confirm_score, delete_score, part_range)):
            raise ValueError("v_max does not combine with confirm_score, delete_score or part_range")
        self.extra_points = 2
        self.v_max, self.max_speed = v_max, (3 * v_max if max_speed is None and v_max else max_speed)
        if association != "gnn":
            raise ValueError("GNNTracker ports Stone Soup's GNN only (association='gnn')")
        if filter != "ekf":
            raise ValueError("GNNTracker ports the extended Kalman filter only (filter='ekf')")
        self.sigma_a, self.range_std, self.angle_std, self.velocity_std = (
            sigma_a,
            range_std,
            math.radians(angle_std_deg),
            velocity_std,
        )
        self.use_angle, self.gate, self.min_points = use_angle, gate, min_points
        self.init_max_misses, self.max_misses, self.cross_velocity_std = init_max_misses, max_misses, cross_velocity_std
        self.q = sigma_a**2
        # opt-in, not part of the Stone Soup port (all None = the verified port, bit for bit)
        self.confirm_score, self.delete_score, self.part_range = confirm_score, delete_score, part_range
        self.part_db, self.pd, self.clutter_density = float(part_db), float(pd), float(clutter_density)
        self._scored = confirm_score is not None or delete_score is not None or part_range is not None
        if use_angle not in (True, False, "auto"):
            raise ValueError("use_angle must be True, False or 'auto'")
        if use_angle != "auto":
            self._set_angle(use_angle)
        with contextlib.suppress(ImportError):  # loading SciPy takes 0.2 s: now, not in the middle of a live run
            import scipy.optimize  # noqa: F401
        self.tracks: list[_Track] = []  # confirmed
        self.holding: list[_Track] = []  # held (tentative)
        self._ids: dict[int, int] = {}
        self._frames = 0
        self.last_assignments: dict = {}

    # ---- detections -----------------------------------------------------------------------
    def _set_angle(self, use_angle: bool) -> None:
        self.use_angle = bool(use_angle)
        dof = 3 if self.use_angle else 2
        p_gate = min(max(chi2_cdf(self.gate, 3), 1e-9), 1 - 1e-9)
        self.missed_distance = math.sqrt(chi2_ppf(p_gate, dof))

    def _measurements(self, detections):
        """(index, z, R, detection) for each usable detection, as ``StoneSoupTracker._to_ss``/``_model``."""
        out = []
        for i, d in enumerate(detections):
            if not (math.isfinite(d.range) and math.isfinite(d.velocity)):
                continue
            rs = d.range_std if d.range_std else self.range_std
            vs = d.velocity_std if d.velocity_std else self.velocity_std
            if self.use_angle:
                if not math.isfinite(d.angle_deg):
                    continue
                a = math.radians(d.angle_std_deg) if d.angle_std_deg else self.angle_std
                z = np.array([mod_bearing(math.radians(d.angle_deg)), d.range, d.velocity], float)
                R = np.diag([a**2, rs**2, vs**2])
            else:
                z = np.array([d.range, d.velocity], float)
                R = np.diag([rs**2, vs**2])
            out.append((i, z, R, d))
        return out

    # ---- predict, gate, assign (DistanceHypothesiser + GNNWith2DAssignment) ----------------------
    def _predict(self, tr: _Track, t: int):
        dt = (t - tr.t) / 10**6  # timedelta.total_seconds()
        F, Q = cv_matrices(dt, self.q, 2 if self.use_angle else 1)
        return F @ tr.x, F @ tr.P @ F.T + Q

    def _associate(self, tracks: list, meas: list, t: int):
        """For each track: (prediction, assigned measurement row or None, measurement prediction)."""
        n_d = len(meas)
        preds, rows = [], []
        if n_d:
            Z = np.array([m[1] for m in meas])
            Rs = np.array([m[2] for m in meas])
        for tr in tracks:
            xp, Pp = self._predict(tr, t)
            if self.use_angle:
                zhat = bearing_range_rate(xp[:, None])[:, 0]
                H = numeric_jacobian(xp)
            else:
                zhat = xp.copy()
                H = np.eye(2)
            cross = Pp @ H.T
            HPH = H @ cross
            mp = {"xp": xp, "Pp": Pp, "zhat": zhat, "cross": cross, "HPH": HPH}
            if n_d:
                S = HPH[None] + Rs
                y = Z - zhat
                if self.v_max:  # speeds go round like angles: the nearest of all the speeds a reading can mean
                    turns = np.floor(y[:, -1] / (2 * self.v_max) + 0.5)
                    y[:, -1] -= 2 * self.v_max * turns
                    mp["wraps"] = -turns
                    if self.use_angle:  # and with another speed goes another angle, if the pipeline worked it out
                        y[:, 0] = [
                            math.radians(_angle_if(m[3], k)) - zhat[0] for m, k in zip(meas, mp["wraps"].astype(int))
                        ]
                if self.use_angle:
                    y[:, 0] = mod_bearing(y[:, 0])
                    delta = -y
                    delta[:, 0] = mod_bearing(delta[:, 0])
                else:
                    delta = -y
                vi = np.linalg.pinv(S)
                d = np.sqrt(np.einsum("ij,ijk,ik->i", delta, vi, delta))
                mp["S"], mp["y"] = S, y
                ok = d < self.missed_distance
                rows.append((d, ok))
            else:
                rows.append((np.zeros(0), np.zeros(0, bool)))
            preds.append(mp)
        assigned = [None] * len(tracks)
        detected = [i for i, (_, ok) in enumerate(rows) if ok.any()]
        if detected:
            n_t = len(detected)
            cost = np.full((n_t, n_d + n_t), np.inf)
            for r, i in enumerate(detected):
                d, ok = rows[i]
                cost[r, :n_d][ok] = d[ok]
                cost[r, n_d + r] = self.missed_distance
            row_ind, col_ind = solve_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if c < n_d:
                    assigned[detected[r]] = int(c)
        return preds, assigned

    def _apply(self, tr: _Track, mp: dict, j, meas, t: int) -> None:
        """``ExtendedKalmanUpdater.update`` for an assigned detection, else keep the prediction."""
        if self._scored:
            self._score(tr, mp, j, meas)
        if j is None:
            tr.append(mp["xp"], mp["Pp"], t, None)
            return
        if self.v_max:
            y, tr.wraps = mp["y"][j], int(mp["wraps"][j])
            tr.misfit += float(y @ np.linalg.solve(mp["S"][j], y))
        S = mp["S"][j]
        K = mp["cross"] @ np.linalg.inv(S)
        P = mp["Pp"] - K @ S @ K.T
        x = mp["xp"] + K @ mp["y"][j]
        tr.append(x, P, t, meas[j][0])

    # ---- opt-in confirmation test (not part of the Stone Soup port) ----------------------------------
    def _score(self, tr: _Track, mp: dict, j, meas) -> None:
        """Blackman and Popoli's sequential log-likelihood-ratio track score (as :class:`radarbench.Tracker`'s
        ``Track.score``) and the running echo power, kept only when an opt-in test is on."""
        if j is None:
            p_gate = chi2_cdf(self.gate, 3) if self.use_angle else chi2_cdf(self.missed_distance**2, 2)
            tr.score += math.log(max(1.0 - self.pd * p_gate, 1e-300))
            return
        S, y = mp["S"][j], mp["y"][j]
        d2 = float(y @ np.linalg.solve(S, y))
        det = float(np.linalg.det(2 * math.pi * S))
        g = math.exp(-0.5 * d2) / math.sqrt(det) if det > 0 else 0.0
        tr.score += math.log(max(self.pd * g / self.clutter_density, 1e-300))
        pw = meas[j][3].power
        if pw is not None and pw > 0:
            p_db = 10 * math.log10(pw)
            tr.power_db = p_db if not math.isfinite(tr.power_db) else 0.7 * tr.power_db + 0.3 * p_db

    def _score_ok(self, tr: _Track) -> bool:
        """Opt-in: the held track's score has reached ``confirm_score`` (always True when that is off)."""
        return self.confirm_score is None or tr.score >= self.confirm_score

    def _weak_part(self, tr: _Track, others) -> bool:
        """Opt-in: ``tr`` is an echo at least ``part_db`` weaker than one of ``others`` within ``part_range``
        (taken as a part of that object, such as a limb's micro-Doppler echo). Never without angle: at equal
        range two objects can be many metres apart across the beam."""
        if self.part_range is None or not self.use_angle or not math.isfinite(tr.power_db):
            return False
        for o in others:
            if o is tr or not math.isfinite(o.power_db) or o.power_db - tr.power_db < self.part_db:
                continue
            if math.hypot(o.x[0] - tr.x[0], o.x[2] - tr.x[2]) <= self.part_range:
                return True
        return False

    # ---- initiation (_RadarInitiator of tracking_stonesoup) ------------------------------------------
    def _start(self, det, idx: int, t: int) -> _Track:
        d = det
        rs = d.range_std if d.range_std else self.range_std
        vs = d.velocity_std if d.velocity_std else self.velocity_std
        if not self.use_angle:
            x, p = np.array([d.range, d.velocity], float), np.diag([rs**2, vs**2])
        else:
            a = math.radians(d.angle_std_deg) if d.angle_std_deg else self.angle_std
            th = math.radians(d.angle_deg)
            u = np.array([math.cos(th), math.sin(th)])
            w = np.array([-math.sin(th), math.cos(th)])
            pos, vel = d.range * u, d.velocity * u
            jp = np.column_stack([u, d.range * w])
            pp = jp @ np.diag([rs**2, a**2]) @ jp.T
            uw = np.column_stack([u, w])
            pv = uw @ np.diag([vs**2, self.cross_velocity_std**2]) @ uw.T
            x = np.array([pos[0], vel[0], pos[1], vel[1]], float)
            p = np.zeros((4, 4))
            p[np.ix_([0, 2], [0, 2])] = pp
            p[np.ix_([1, 3], [1, 3])] = pv
        return _Track(x, p, t, (t, idx))

    def _hold(self, rest, now: int) -> list:
        """One frame for the held tracks and new ones, on the detections no confirmed track took; returns those promoted."""
        sure, taken = [], set()
        if self.holding:
            preds, assigned = self._associate(self.holding, rest, now)
            keep = []
            for tr, mp, j in zip(self.holding, preds, assigned):
                self._apply(tr, mp, j, rest, now)
                if j is not None:
                    taken.add(j)
                if self._scored:
                    continue
                if tr.n_updates >= self.min_points:
                    tr.confirmed = True
                    sure.append(tr)
                else:
                    keep.append(tr)
            if self._scored:  # opt-in tests (not part of the port): decided once every held track is updated
                ready = [tr for tr in self.holding if tr.n_updates >= self.min_points and self._score_ok(tr)]
                for tr in self.holding:
                    if tr in ready and not self._weak_part(tr, self.tracks + ready):
                        tr.confirmed = True
                        sure.append(tr)
                    else:
                        keep.append(tr)
            self.holding = [
                tr
                for tr in keep
                if not tr.stale(self.init_max_misses)
                and not (self.delete_score is not None and tr.score < self.delete_score)
            ]
        self.holding += [self._start(m[3], m[0], now) for k, m in enumerate(rest) if k not in taken]
        return sure

    # ---- speeds that wrap (not part of the Stone Soup port) ------------------------------------------
    def _hold_guesses(self, rest, now: int) -> list:
        """:meth:`_hold` with ``v_max``: every guess at how often the first reading wrapped is a family of held tracks.

        The families do not compete for detections, since at most one of them is true.
        """
        span = 2 * self.v_max
        most = int(math.ceil((self.max_speed + self.v_max) / span))
        ready, families = [], []
        for guess in range(-most, most + 1):
            family = [tr for tr in self.holding if tr.guess == guess]
            taken = set()
            if family:
                preds, assigned = self._associate(family, rest, now)
                for tr, mp, j in zip(family, preds, assigned):
                    self._apply(tr, mp, j, rest, now)
                    if j is not None:
                        taken.add(j)
            family = [tr for tr in family if not tr.stale(self.init_max_misses)]
            for k, m in enumerate(rest):
                if k in taken or (guess and abs(m[3].velocity + guess * span) > self.max_speed):
                    continue
                first = replace(m[3], velocity=m[3].velocity + guess * span, angle_deg=_angle_if(m[3], guess))
                tr = self._start(first, m[0], now)
                tr.guess = tr.wraps = guess
                family.append(tr)
            families += family
        self.holding = families
        for tr in families:
            # a speed the radar did not read needs more proof: three guesses are three chances to fit noise by luck
            enough = self.min_points + (self.extra_points if tr.guess else 0)
            if tr.n_updates >= enough and self._settled(tr, families):
                ready.append(tr)
        # of tracks that end on the same detection now, the best fit is the object; the others were other guesses
        ready.sort(key=lambda tr: (tr.misfit / tr.n_updates, abs(tr.guess)))
        sure, spots = [], set()
        for tr in ready:
            if tr.det is not None and tr.det not in spots:
                spots.add(tr.det)
                tr.confirmed = True
                sure.append(tr)
        self.holding = [tr for tr in families if tr not in sure and (tr.det is None or tr.det not in spots)]
        return sure

    def _settled(self, tr: _Track, families: list, margin: float = 9.0, patience: int = 4) -> bool:
        """True once ``tr`` fits clearly better than every other guess about the same object.

        ``misfit`` adds up squared misses in units of their expected spread. A lead of 9 is a likelihood ratio of
        about 90 to 1. A guess that was already dropped has lost. After ``patience`` times ``min_points`` updates the
        best fit is taken anyway: then the guesses differ by less than the noise.
        """
        rivals = [o for o in families if o is not tr and o.birth == tr.birth]
        lead = min((o.misfit - tr.misfit for o in rivals), default=math.inf)
        return lead > margin or (lead >= 0 and tr.n_updates >= patience * self.min_points)

    # ---- public ------------------------------------------------------------------------------------
    def update(self, detections, t: float) -> list[GNNTrack]:
        """Advance to time ``t`` (s), ingest ``detections``, return the confirmed tracks."""
        now = time_us(t)
        if self.use_angle == "auto":  # decided once, by the first frame with a usable detection
            usable = [d for d in detections if math.isfinite(d.range) and math.isfinite(d.velocity)]
            if not usable:
                return []
            self._set_angle(any(math.isfinite(d.angle_deg) for d in usable))
        meas = self._measurements(detections)
        self._frames += 1
        # confirmed tracks: GNN on all detections
        preds, assigned = self._associate(self.tracks, meas, now)
        used = set()
        for tr, mp, j in zip(self.tracks, preds, assigned):
            self._apply(tr, mp, j, meas, now)
            if j is not None:
                used.add(j)
        self.tracks = [tr for tr in self.tracks if not tr.stale(self.max_misses + 1)]
        # MultiMeasurementInitiator: held tracks on the rest, promotion, deletion, new held tracks
        rest = [m for k, m in enumerate(meas) if k not in used]
        sure = self._hold(rest, now) if not self.v_max else self._hold_guesses(rest, now)
        self.tracks += sure
        self.last_assignments = {tr.birth: (tr.det if tr.t == now else None) for tr in self.tracks + self.holding}
        return [self._view(tr) for tr in self._ordered()]

    @property
    def confirmed_tracks(self) -> list[GNNTrack]:
        return [self._view(tr) for tr in self._ordered()]

    def snapshot(self) -> list[dict]:
        """Every live track (confirmed and held) after the last update: ``birth`` (time in microseconds,
        index of the starting detection), ``confirmed``, ``det`` (index of the detection that updated it
        in the last frame, or None), ``x`` and ``P`` in the internal order ([boresight, its rate, side,
        its rate], or [range, range rate]). For checking the port against Stone Soup."""
        return [
            {
                "birth": tr.birth,
                "confirmed": tr.confirmed,
                "det": self.last_assignments.get(tr.birth),
                "x": tr.x.copy(),
                "P": tr.P.copy(),
            }
            for tr in self.tracks + self.holding
        ]

    def _ordered(self) -> list:
        """Confirmed tracks in the order ``StoneSoupTracker._ordered`` uses (first time, first state,
        number of states), so ids are numbered the same way."""
        return sorted(self.tracks, key=lambda tr: (tr.birth[0], tr.first_x, tr.n_states))

    def _view(self, tr: _Track) -> GNNTrack:
        key = tr.uid
        if key not in self._ids:
            self._ids[key] = len(self._ids) + 1
        p = np.asarray(tr.P, float)
        if not self.use_angle:
            return GNNTrack(
                self._ids[key],
                float(tr.x[0]),
                float(tr.x[1]),
                float("nan"),
                np.full(4, np.nan),
                p,
                tr.n_states,
                kind="range",
                source=tr,
                wraps=tr.wraps,
            )
        b, vb, s, vs = (float(v) for v in tr.x)
        r = math.hypot(b, s)
        rv = float((b * vb + s * vs) / max(r, 1e-9))
        state = np.array([s, b, vs, vb])
        perm = [2, 0, 3, 1]
        return GNNTrack(
            self._ids[key],
            r,
            rv,
            math.degrees(math.atan2(s, b)),
            state,
            p[np.ix_(perm, perm)],
            tr.n_states,
            source=tr,
            wraps=tr.wraps,
        )


#: Tracker names accepted by :func:`make_tracker` (and ``tracker=`` in the bench and Studio): ``"gnn"``,
#: this port of Stone Soup's GNN tracker (the default), and ``"radarbench"``, RadarBench's own
#: :class:`radarbench.tracking.Tracker` (beta: fewer false tracks and duplicates, loses more people).
TRACKERS = ("gnn", "radarbench")
DEFAULT_TRACKER = "gnn"


def make_tracker(tracker: str = DEFAULT_TRACKER, **kwargs):
    """A new tracker by name: :class:`GNNTracker` for ``"gnn"`` (the default) or
    :class:`radarbench.tracking.Tracker` for ``"radarbench"`` (also ``"classic"``), with ``kwargs``.
    For ``"gnn"``, ``use_angle`` defaults to ``"auto"`` (angle used when the radar measures it)."""
    name = {"classic": "radarbench"}.get(tracker, tracker)
    if name == "gnn":
        kwargs.setdefault("use_angle", "auto")
        try:
            return GNNTracker(**kwargs)
        except TypeError as e:
            raise TypeError(
                f"{e}. GNNTracker (the default tracker) does not take these settings; for "
                "RadarBench's own tracker pass tracker='radarbench'"
            ) from None
    if name == "radarbench":
        from .tracking import Tracker

        return Tracker(**kwargs)
    raise ValueError(f"tracker must be one of {TRACKERS}, not {tracker!r}")
