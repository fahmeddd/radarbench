"""Multi-target tracking: EKF / IMM filters, gating, GNN / JPDA association,
track management and tracking metrics.

First principles
----------------
Single-frame detections are noisy, incomplete and include false alarms. A
tracker uses the fact that real objects move smoothly to (a) average out
measurement noise, (b) estimate what a single frame cannot give (the full 2-D
velocity, not just its radial part) and (c) reject false alarms that do not
persist. Every frame it repeats four steps:

1. **Predict.** Move each track forward to the new time with a *motion model*
   (constant velocity, constant turn, or a mix of both: IMM) and grow its
   uncertainty, because nobody told us how the target accelerated meanwhile.
2. **Gate.** For every (track, detection) pair compute the *Mahalanobis
   distance* d^2 = y^T S^-1 y: the miss distance ``y`` between what was measured
   and what the track predicted, measured in units of the expected spread ``S``.
   If the track is right, d^2 follows a chi-square law, so a threshold on it
   (the gate) keeps 99 % of the true detections while rejecting most others.
3. **Associate.** Decide which detection belongs to which track. *GNN* (global
   nearest neighbour) picks the one-to-one assignment with the smallest total
   distance (Hungarian algorithm). *JPDA* (joint probabilistic data
   association) does not commit: it weighs every detection in a track's gate by
   the probability that it came from that track, which helps when targets are
   closer together than the measurement noise.
4. **Update and manage.** Blend each track with its detection(s) using the
   Kalman gain; start *tentative* tracks from unexplained detections, *confirm*
   them after M hits in their first N frames, and *delete* tracks that go
   unseen for too long.

**State and measurements.** A track with range and angle carries
``[x, y, vx, vy, omega]`` (``y`` along boresight, ``omega`` the turn rate,
counter-clockwise positive). The radar measures range, azimuth and radial
velocity::

    r = sqrt(x^2 + y^2),  theta = atan2(x, y),  vr = (x vx + y vy) / r

These are non-linear in the state, so the *extended* Kalman filter (EKF)
linearises them around the current estimate (the Jacobian ``H``), and the
update is iterated (re-linearised at the new estimate until it settles) so
that the track agrees with a precise Doppler measurement. Including
``vr`` matters: Doppler is usually the most precise thing a radar measures,
and because the line of sight rotates as a target crosses, successive Doppler
measurements reveal the cross-range velocity too.

**Radars that measure less.** A detection without range (CW Doppler radar,
``range = nan``) starts a 1-D *Doppler track* of radial velocity only; a
detection without angle (single receive channel, or ``use_angle=False``, or
``angle_deg = nan``) starts a *range track* of ``[r, vr]``. Neither can know the
2-D position or velocity, so those properties are NaN instead of a guess.

**Track quality.** Each track carries the sequential log-likelihood-ratio
score of Blackman & Popoli (1999, sec. 6.2): every hit adds
``ln(Pd N(y; 0, S) / lambda)`` (how much better "a real target" explains the
detection than "clutter of density lambda"), every miss adds
``ln(1 - Pd Pg)``. ``Track.quality`` = 1 / (1 + exp(-score)) is the
probability the track is real under that model.

Limitations: the plane of range and azimuth only (elevation ignored; use slant
range), velocity beyond the radar's unambiguous limit aliases and is not
unwrapped, and JPDA can pull tracks of targets that stay very close toward each
other ("coalescence", Blom & Bloem 2000).

References: Bar-Shalom, Li & Kirubarajan, *Estimation with Applications to
Tracking and Navigation* (2001); Blackman & Popoli, *Design and Analysis of
Modern Tracking Systems* (1999); Schuhmacher et al. (2008) OSPA; Rahmathullah
et al. (2017) GOSPA. See docs/tracking.md and docs/references.md.
"""

from __future__ import annotations

import functools
import math
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .detection import Detection

# ===========================================================================
# small maths helpers (chi-square without SciPy, Gaussians)
# ===========================================================================


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _gammainc_lower(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x) (series / continued fraction)."""
    if x <= 0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1:  # series
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return s * math.exp(-x + a * math.log(x) - gln)
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)  # Lentz continued fraction for Q
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - gln) * h


def chi2_cdf(x: float, dof: float) -> float:
    """P(chi-square with ``dof`` degrees of freedom <= x)."""
    return _gammainc_lower(dof / 2.0, x / 2.0)


def chi2_ppf(p: float, dof: float) -> float:
    """Inverse of :func:`chi2_cdf`: the value a chi-square variable stays below with probability ``p``."""
    if not 0 < p < 1:
        raise ValueError("p must be between 0 and 1")
    lo, hi = 0.0, dof + 10 * math.sqrt(2 * dof) + 20
    while chi2_cdf(hi, dof) < p:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if chi2_cdf(mid, dof) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chi2_interval(dof: int, n_runs: int = 1, prob: float = 0.95) -> tuple[float, float]:
    """Two-sided ``prob`` interval for a chi-square statistic averaged over ``n_runs``
    independent runs (Bar-Shalom et al. 2001, sec. 5.4): ``n_runs * mean`` is
    chi-square with ``n_runs * dof`` degrees of freedom. Use it to judge NEES/NIS."""
    k = dof * n_runs
    a = (1 - prob) / 2
    return chi2_ppf(a, k) / n_runs, chi2_ppf(1 - a, k) / n_runs


def gate_volume(threshold: float, cov: np.ndarray) -> float:
    """Volume of the ellipsoid ``y^T S^-1 y <= threshold`` (units of the measurement space)."""
    n = cov.shape[0]
    c_n = math.pi ** (n / 2) / math.gamma(n / 2 + 1)
    return c_n * threshold ** (n / 2) * math.sqrt(max(np.linalg.det(cov), 0.0))


def _gauss(d2: float, s: np.ndarray) -> float:
    det = np.linalg.det(2 * math.pi * s)
    return math.exp(-0.5 * d2) / math.sqrt(det) if det > 0 else 0.0


# ===========================================================================
# measurement model (kept for backwards compatibility)
# ===========================================================================


def measurement_model(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predicted measurement [r, theta(rad), vr] and its Jacobian for state x = [x, y, vx, vy, ...].

    The Jacobian has as many columns as ``x`` has entries (the turn rate, if
    present, does not appear in the measurement, so its column is zero).
    """
    if not (isinstance(x, np.ndarray) and x.dtype == np.float64):  # e.g. float32: keep its own arithmetic
        px, py, vx, vy = x[:4]
        r = max(math.hypot(px, py), 1e-6)
        vr = (px * vx + py * vy) / r
        h = np.zeros((3, len(x)))
        h[0, :2] = px / r, py / r
        h[1, :2] = py / r**2, -px / r**2
        h[2, :4] = (vx - vr * px / r) / r, (vy - vr * py / r) / r, px / r, py / r
        return np.array([r, math.atan2(px, py), vr]), h
    px, py, vx, vy = x[:4].tolist()  # float64 -> Python floats: the same IEEE arithmetic, less overhead
    r, vr, h = _radar_jacobian(px, py, vx, vy, len(x))
    return np.array([r, math.atan2(px, py), vr]), h


def _measurement_jacobian(x: np.ndarray) -> np.ndarray:
    """The Jacobian of :func:`measurement_model` alone (the same numbers, without the prediction)."""
    if not (isinstance(x, np.ndarray) and x.dtype == np.float64):
        return measurement_model(x)[1]
    return _radar_jacobian(*x[:4].tolist(), len(x))[2]


def _radar_jacobian(px: float, py: float, vx: float, vy: float, n: int):
    """``(r, vr, H)`` of :func:`measurement_model` from plain floats.

    The tracker evaluates this Jacobian ~10 times per track and frame (the second-order terms
    differentiate it numerically), so it is written for speed: plain Python floats and one array
    built from a list. The arithmetic is the same, operation by operation, as filling a zero matrix.
    """
    r = max(math.hypot(px, py), 1e-6)
    vr = (px * vx + py * vy) / r
    a, b = px / r, py / r
    pad = [0.0] * (n - 4)
    h = np.array(
        [
            [a, b, 0.0, 0.0, *pad],
            [py / r**2, -px / r**2, 0.0, 0.0, *pad],
            [(vx - vr * px / r) / r, (vy - vr * py / r) / r, a, b, *pad],
        ]
    )
    return r, vr, h


# ===========================================================================
# motion models
# ===========================================================================


def _cv_q(dt: float, sigma_a: float) -> np.ndarray:
    """Process-noise covariance for one axis (position, velocity) over a step ``dt``.

    The unknown acceleration is modelled as *continuous* white noise (Bar-Shalom
    et al. 2001, sec. 6.2.2), scaled so that the velocity spread after one step is
    ``sigma_a * dt``: position variance ``sigma_a^2 dt^4 / 3``, velocity variance
    ``sigma_a^2 dt^2``, covariance ``sigma_a^2 dt^3 / 2``.

    Why not the simpler "piecewise-constant" model (acceleration fixed during each
    step, position variance ``dt^4 / 4``)? That one makes the position and velocity
    kicks *perfectly* correlated: the only surprise it allows is "range moved by
    exactly ``dt/2`` times the velocity change". A radar that measures range to
    millimetres and Doppler to millimetres per second then sees any other mix
    (a real target's acceleration changes during the step) as wildly unlikely, and
    the gate throws the detection away while the target accelerates. With
    continuous noise the two kicks are correlated by sqrt(3)/2, not 1, so every
    combination stays possible.
    """
    return np.array([[dt**4 / 3, dt**3 / 2], [dt**3 / 2, dt**2]]) * sigma_a**2


class MotionModel:
    """How a target is assumed to move between frames (state ``[x, y, vx, vy, omega]``)."""

    name = "model"

    def predict(self, x: np.ndarray, p: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    @property
    def uses_turn_rate(self) -> bool:
        return False


class ConstantVelocity(MotionModel):
    """Straight line at constant speed; unknown accelerations are white noise of
    std ``sigma_a`` (m/s^2) on each axis. The turn rate is carried unchanged and
    unused (so it can be mixed with a turn model in an IMM)."""

    name = "CV"

    def __init__(self, sigma_a: float = 3.0):
        self.sigma_a = float(sigma_a)

    def predict(self, x, p, dt):
        f = np.eye(5)
        f[0, 2] = f[1, 3] = dt
        q = np.zeros((5, 5))
        q1 = _cv_q(dt, self.sigma_a)
        q[np.ix_([0, 2], [0, 2])] = q1
        q[np.ix_([1, 3], [1, 3])] = q1
        return f @ x, f @ p @ f.T + q

    def __repr__(self):
        return f"ConstantVelocity(sigma_a={self.sigma_a})"


def _ct_terms(w: float, t: float):
    """sin(wt)/w, (1-cos wt)/w and their derivatives in w (series near w = 0)."""
    u = w * t
    if abs(u) < 1e-4:
        return (t * (1 - u * u / 6), w * t * t / 2 * (1 - u * u / 12), -w * t**3 / 3, t * t / 2 - u * u * t * t / 8)
    s, c = math.sin(u), math.cos(u)
    return s / w, (1 - c) / w, (t * c * w - s) / w**2, (t * s * w - (1 - c)) / w**2


class ConstantTurn(MotionModel):
    """Coordinated turn: constant speed along a circle at turn rate ``omega``
    (rad/s, counter-clockwise positive) (Bar-Shalom et al. 2001, sec. 11.7.2).

    The velocity vector rotates by ``omega*dt`` each step and the position moves
    along the arc. ``omega`` is part of the state and is estimated; it drifts as
    a random walk of std ``sigma_omega`` rad/s per sqrt(s). ``sigma_a`` (m/s^2)
    covers speed changes. Non-linear in ``omega``, so the covariance is
    propagated with the Jacobian (EKF).
    """

    name = "CT"

    def __init__(self, sigma_a: float = 1.0, sigma_omega: float = 0.1):
        self.sigma_a = float(sigma_a)
        self.sigma_omega = float(sigma_omega)

    @property
    def uses_turn_rate(self) -> bool:
        return True

    def predict(self, x, p, dt):
        px, py, vx, vy, w = x
        sw, cw, dsw, dcw = _ct_terms(w, dt)
        s, c = math.sin(w * dt), math.cos(w * dt)
        xn = np.array([px + sw * vx - cw * vy, py + cw * vx + sw * vy, c * vx - s * vy, s * vx + c * vy, w])
        f = np.array(
            [
                [1, 0, sw, -cw, dsw * vx - dcw * vy],
                [0, 1, cw, sw, dcw * vx + dsw * vy],
                [0, 0, c, -s, -dt * s * vx - dt * c * vy],
                [0, 0, s, c, dt * c * vx - dt * s * vy],
                [0, 0, 0, 0, 1.0],
            ]
        )
        q = np.zeros((5, 5))
        q1 = _cv_q(dt, self.sigma_a)
        q[np.ix_([0, 2], [0, 2])] = q1
        q[np.ix_([1, 3], [1, 3])] = q1
        q[4, 4] = self.sigma_omega**2 * dt
        return xn, f @ p @ f.T + q

    def __repr__(self):
        return f"ConstantTurn(sigma_a={self.sigma_a}, sigma_omega={self.sigma_omega})"


class IMM:
    """Interacting Multiple Model set (Blom & Bar-Shalom 1988).

    A manoeuvring target sometimes flies straight and sometimes turns; no single
    motion model fits both. The IMM runs one filter per model and keeps the
    probability ``mu`` that each model is the one in force. Every frame it

    1. *mixes*: each filter restarts from a blend of all filters' estimates,
       weighted by the chance the target switched model (``transition[i, j]`` =
       P(model j now | model i before));
    2. predicts and updates every filter;
    3. re-weights ``mu`` by how well each filter predicted the detection (its
       likelihood);
    4. reports the ``mu``-weighted combination.

    Straight flight -> the quiet CV filter predicts best and dominates (low
    noise); a turn -> the CT filter wins within a few frames (no lag).
    """

    def __init__(self, models: Sequence[MotionModel], transition=None, initial_probs=None, p_stay: float = 0.95):
        self.models = list(models)
        n = len(self.models)
        if n == 0:
            raise ValueError("IMM needs at least one motion model")
        if transition is None:
            transition = np.full((n, n), (1 - p_stay) / max(n - 1, 1))
            np.fill_diagonal(transition, p_stay if n > 1 else 1.0)
        self.transition = np.asarray(transition, float)
        if self.transition.shape != (n, n) or not np.allclose(self.transition.sum(axis=1), 1):
            raise ValueError("transition must be n x n with rows summing to 1 (they are probabilities)")
        self.initial_probs = np.full(n, 1.0 / n) if initial_probs is None else np.asarray(initial_probs, float)

    @property
    def uses_turn_rate(self) -> bool:
        return any(m.uses_turn_rate for m in self.models)

    def __repr__(self):
        return f"IMM({self.models})"


# ===========================================================================
# tracks
# ===========================================================================

_KIND_COMPS = {"xy": ("r", "a", "v"), "range": ("r", "v"), "doppler": ("v",)}


@functools.cache
def _comp_index(kind: str, comps: tuple) -> list:
    """Positions of the measurement components ``comps`` in a ``kind`` track's full measurement
    (a list, for fancy indexing; shared between calls, so never modified)."""
    full = _KIND_COMPS[kind]
    return [full.index(c) for c in comps]


@dataclass
class Track:
    """A tracked object.

    ``state`` is ``[x, y, vx, vy]`` (m, m/s) and ``cov`` its 4x4 covariance for
    tracks with range and angle (``kind == "xy"``). Range-only tracks
    (``kind == "range"``, state ``[r, vr]``) and Doppler-only tracks
    (``kind == "doppler"``, state ``[vr]``) keep their estimate in
    ``filter_state`` / ``filter_cov`` and have NaN in ``state``.

    ``status`` is ``"tentative"``, ``"confirmed"`` or ``"deleted"``; ``score`` the
    log-likelihood-ratio track score and ``quality`` the matching probability
    that the track is a real object. ``model_probs`` are the IMM model
    probabilities (one per motion model). ``last_nis`` is the normalised
    innovation squared of the last GNN update (``last_nis_dof`` degrees of
    freedom), for consistency checks.
    """

    id: int
    state: np.ndarray
    cov: np.ndarray
    hits: int = 1
    misses: int = 0
    age: int = 1
    confirmed: bool = False
    history: list = field(default_factory=list)
    kind: str = "xy"
    status: str = "tentative"
    score: float = 0.0
    born: float = 0.0
    confirmed_at: float | None = None
    model_probs: np.ndarray | None = None
    filter_state: np.ndarray | None = None
    filter_cov: np.ndarray | None = None
    last_nis: float = float("nan")
    last_nis_dof: int = 0
    window: list = field(default_factory=list, repr=False)
    frame: str = "radar"
    ego: object = field(default=None, repr=False)  # world frame: the radar's EgoState at the last update
    _xs: list = field(default_factory=list, repr=False)
    _ps: list = field(default_factory=list, repr=False)
    _meas: list = field(default_factory=list, repr=False)  # (t, range, velocity, range_std) of each hit
    _power_db: float = float("nan")  # running mean echo power of its detections, dB (for merging)

    @property
    def quality(self) -> float:
        """Probability (0..1) that this track is a real object (from ``score``)."""
        return 1.0 / (1.0 + math.exp(-max(min(self.score, 700.0), -700.0)))

    def _z_radar(self) -> np.ndarray:
        """[range, azimuth rad, radial velocity] relative to the radar (world frame: at the last update)."""
        if self.frame == "world":
            from .egomotion import world_measurement_model

            return world_measurement_model(self.state, self.ego)[0]
        return measurement_model(self.state)[0]

    @property
    def range(self) -> float:
        if self.kind == "xy":
            if self.frame == "world":
                return float(self._z_radar()[0])
            return float(math.hypot(self.state[0], self.state[1]))
        return float(self.filter_state[0]) if self.kind == "range" else float("nan")

    @property
    def angle_deg(self) -> float:
        if self.kind == "xy":
            if self.frame == "world":
                return float(math.degrees(self._z_radar()[1]))
            return float(math.degrees(math.atan2(self.state[0], self.state[1])))
        return float("nan")

    @property
    def radial_velocity(self) -> float:
        if self.kind == "xy":  # relative to the radar (what the Doppler measures)
            return float(self._z_radar()[2])
        return float(self.filter_state[-1] if self.kind == "doppler" else self.filter_state[1])

    @property
    def speed(self) -> float:
        return float(math.hypot(self.state[2], self.state[3])) if self.kind == "xy" else float("nan")

    @property
    def ground_velocity(self) -> np.ndarray:
        """World-frame (ground) velocity [east, north], m/s: only for world-frame
        tracks (``Tracker(frame="world")``); NaN otherwise."""
        if self.kind == "xy" and self.frame == "world":
            return np.asarray(self.state[2:4], float).copy()
        return np.full(2, np.nan)

    @property
    def ground_radial_velocity(self) -> float:
        """World velocity along the line of sight from the radar (ego-compensated
        radial velocity), m/s; NaN unless a world-frame track."""
        if self.kind != "xy" or self.frame != "world":
            return float("nan")
        p = np.zeros(3) if self.ego is None or self.ego.position is None else self.ego.position
        d = np.asarray(self.state[:2], float) - p[:2]
        return float(d @ self.state[2:4] / max(np.linalg.norm(d), 1e-9))

    @property
    def turn_rate(self) -> float:
        """Estimated turn rate, rad/s (counter-clockwise positive); NaN without 2-D state."""
        return float(self.filter_state[4]) if self.kind == "xy" else float("nan")


# ===========================================================================
# tracker
# ===========================================================================


class Tracker:
    """Multi-target tracker: EKF or IMM filters, Mahalanobis gating, GNN or JPDA
    association, and M-of-N track management.

    Parameters (the first eight keep their old meaning)
    ----------
    sigma_a : float
        Std of unmodelled acceleration, m/s^2 (larger = more agile targets).
    range_std, angle_std_deg, velocity_std : float
        Measurement noise (1-sigma) of a detection that does not carry its own.
        A detection's own ``range_std`` / ``angle_std_deg`` / ``velocity_std``
        (the pipeline sets them from each detection's SNR) override these.
    gate : float
        Mahalanobis distance^2 threshold for a 3-component (range, angle,
        velocity) detection. 11.34 is the 99 % point of a chi-square with 3
        degrees of freedom; detections with fewer components use the threshold
        with the same probability for their number of components.
    confirm_hits : int
        M of the M-of-N confirmation rule: hits needed in a track's first
        ``confirm_window`` frames before it is reported.
    max_misses : int
        A confirmed track is deleted after more than this many consecutive misses.
    cross_velocity_std : float
        Initial uncertainty of the velocity across the line of sight (Doppler
        only measures the radial part), m/s.
    confirm_window : int
        N of the M-of-N rule. A tentative track is deleted as soon as M hits in
        its first N frames are impossible, or after ``tentative_max_misses``
        consecutive misses. (3-of-5 with 2 consecutive misses is the old rule.)
        ``None`` (opt-in): no window. A tentative track is confirmed at its M-th
        hit whenever that comes, and ends only after ``tentative_max_misses``
        misses in a row (Stone Soup's MultiMeasurementInitiator works this way).
        Why: a weak, flickering echo (a walking person) is often missed in two
        scattered frames out of six; a fixed window then throws away a real
        object's track and starts again from zero, while a false alarm rarely
        survives two misses in a row anyway.
    association : {"gnn", "jpda", "nn"}
        ``"gnn"``: optimal one-to-one assignment (Hungarian algorithm, each
        assignment costs ``d^2 - gate``, so leaving a track unassigned costs the
        gate). ``"jpda"``: probabilistic weights over all feasible joint
        assignments (exact enumeration per cluster; Fitzgerald's "cheap JPDA" if
        a cluster has more than ``jpda_max_hypotheses``). ``"nn"``: the old greedy
        closest-pair-first rule.
    motion : {"cv", "ct", "imm", "adaptive"} or MotionModel or IMM
        ``"imm"`` = IMM of ConstantVelocity(sigma_a) and
        ConstantTurn(sigma_a, turn_rate_std). ``"adaptive"`` = IMM of a quiet
        ConstantVelocity(sigma_a / 30), an agile ConstantVelocity(sigma_a) and
        ConstantTurn(sigma_a / 3, turn_rate_std): it smooths the Doppler of a
        steady target (the quiet model wins) and still follows accelerations and
        turns (the other two take over). With the default ``"cv"`` and
        ``sigma_a`` = 3 m/s^2 the velocity may change by 0.3 m/s per 0.1 s frame,
        far more than a typical Doppler error, so the filter cannot average
        Doppler noise away: tracked radial velocity then equals the raw Doppler,
        no better and no worse. See docs/tracking.md.
    turn_rate_std : float
        Random-walk std of the turn rate in the "ct"/"imm" presets, rad/s/sqrt(s);
        also the initial turn-rate uncertainty (rad/s) when a model uses turn rate.
    pd : float
        Probability that a real target is detected in a frame (JPDA, score).
    clutter_density : float
        False alarms per frame per unit volume of measurement space (per
        m x rad x m/s for range+angle+Doppler detections); see
        :meth:`clutter_density_from`. Used by JPDA and the track score.
    birth_density : float or None
        Density of new targets in the same units; the initial score is
        ln(birth_density / clutter_density) (None = equal, score 0).
    birth_exclusion_probability : float
        A detection that no track took does not start a new track if it lies
        within this probability's gate of a track that got no detection this
        frame (it is most likely that track's own detection, just outside the
        99 % gate). 0 switches the rule off.
    use_angle : bool
        False ignores angles (e.g. a single-channel radar that reports 0 deg).
    second_order : bool
        Add the second-order (curvature) terms of the radial-velocity equation to
        the *predicted* measurement used for gating and track scoring.
    iterations : int
        Maximum passes of the iterated EKF update for range+angle tracks (it
        stops early once the state stops moving). 1 = the plain EKF update.
        Iterating makes the track's radial velocity agree with a precise Doppler
        measurement instead of with a straight-line approximation of it.
    iteration_guard : bool
        Divergence guard on the iterated update (default True since 17 Dec 2026;
        False = the old, unguarded passes). Each pass is kept only if it lowers
        the update's cost (prediction misfit + measurement misfit), with the step
        halved up to 8 times otherwise, and the plain EKF answer wins whenever it
        is better. Without it, detections whose noise is far smaller than their
        real scatter could drag the iterated update tens of metres off course.
    frame : {"radar", "world"}
        Ego-motion compensation (docs/egomotion.md). ``"radar"`` (default, the
        old behaviour): tracks live in the radar's own frame, so on a moving radar
        a parked car moves at minus the radar's velocity. ``"world"``: tracks
        live on the ground (x east, y north, metres): the filter predicts each
        detection from the target's world state AND the radar's position,
        attitude and velocity at that instant, so moving targets get their
        ground velocity and stationary objects read ~0. The radar's motion comes
        from ``update(..., ego=...)``, else from ``platform``, else is estimated
        from each frame's own detections (:func:`radarbench.egomotion.estimate_ego_velocity`).
        Without a known position the radar's path is dead-reckoned from its
        velocity, starting at the origin; without a known attitude the last one
        (identity at the start: boresight north) is held. Doppler cannot see
        rotation: **when the radar turns, pass a Platform or an EgoState with the
        heading (e.g. from a yaw-rate gyro)**, or ground velocities come out
        rotated. With no attitude given, the tracker raises a RuntimeWarning
        (once) when parked objects appear to circle the radar faster than
        ``turn_warning_deg`` (1 deg/s), the signature of an unseen turn. The ego-velocity
        covariance is added to each Doppler's variance along its line of sight.
    platform : Platform-like, optional
        World frame: the radar's motion and attitude over time
        (:func:`radarbench.egomotion.ego_state_from_platform`).
    ego_estimator : dict, optional
        Keyword arguments for :func:`radarbench.egomotion.estimate_ego_velocity`
        when the ego velocity is estimated from the detections.
    target_height : float
        World frame: height of tracked objects above the radar, m (0 = same height).
    range_rate_check : float or None
        Doppler / range-rate consistency test for confirmation, tolerance in m/s
        (None = off, the old behaviour). First principles: a real object's range
        changes at exactly the speed its Doppler says (d|r|/dt = radial
        velocity, also for an object crossing at an angle). An echo that is not an
        object breaks that: a spurious tone or leakage sits at a fixed range with
        a non-zero Doppler, a Doppler sidelobe or limb echo sits at an object's
        range (moving at the body's speed) with another Doppler, and a range
        sidelobe ridge scatters in range. A tentative track is confirmed only
        when, besides M of N hits, the straight-line slope of its measured ranges
        over at least ``range_rate_span`` seconds agrees with its mean measured
        Doppler within ``range_rate_check`` plus 3 sigma of the slope (sigma from
        the detections' range uncertainty, or from the scatter of the ranges
        about the line when that is larger, as for an extended object). Until it agrees it stays tentative (not
        reported); it is re-tested on each hit. Tracks without range skip the test.
    range_rate_span : float
        Seconds of hits the consistency test needs before it can confirm (a
        longer span measures the range slope better: 0.4 s with 0.1 m range noise
        gives about 0.3 m/s).
    merge_range, merge_velocity, merge_frames : float, float, int
        Extended-object track merging (``merge_range=None`` = off, the old
        behaviour). A car is several metres long and its front, wheels and rear
        echo separately, so it can carry two tracks. But all parts of one rigid
        object share one radial velocity and stay a fixed distance apart, while
        two separate objects rarely stay that close at the same speed for long.
        Two confirmed tracks closer than ``merge_range`` metres (in range for
        range tracks, in position for range+angle tracks) whose radial velocities
        differ by less than ``merge_velocity`` m/s for ``merge_frames``
        consecutive frames are one object: the track with the weaker echo (running
        mean detection power) is deleted, since the strongest echo is the body of
        the object and weaker ones its parts or ghosts. ``Tracker.merged`` lists
        (kept id, removed id). A tentative track that already moves with a
        confirmed one is not confirmed at all if its echo is weaker (it is a
        part of that object, reported only if that track ends); if it is
        stronger it is confirmed and takes over (the weaker one is deleted).
    sidelobe_db, sidelobe_velocity : float or None, float
        Sidelobe birth blanking (``sidelobe_db=None`` = off, the old behaviour).
        A strong echo leaks into other range cells *at its own Doppler* (range
        sidelobes of the window, and spurs along that Doppler row), and those
        leaks move in range exactly as the strong echo does, so they pass every
        motion test. What gives them away is that they share the strong echo's
        Doppler while being much weaker. A detection that no track took does not
        start a new track when another detection in the same frame, within
        ``sidelobe_velocity`` m/s in Doppler, is stronger by more than
        ``sidelobe_db`` dB. The cost: a genuinely weaker object moving at the
        same radial speed as a much stronger one (a person beside a car, at the
        car's speed) is not started while that lasts; existing tracks are never
        affected.
    confirmed_first : bool
        Track-priority association (GNN and NN only; ``False`` = the old
        behaviour). The confirmed tracks are assigned their detections first,
        and the tentative tracks share the detections that are left. Without it
        a young duplicate track (a second echo of the same object that has not
        been confirmed) competes on equal terms and can take the detection that
        the object's own confirmed track needed, so the reported track misses a
        frame in which the object was seen. A confirmed track has already shown
        it is real; a tentative one has not, so it should not win a tie.
    report_misses : int or None
        Report a confirmed track only while it has missed at most this many
        frames in a row (``None`` = report it until it is deleted, the old
        behaviour). The track is still kept and predicted until ``max_misses``,
        so it carries on with the same id when its detections come back. Why: a
        track that coasts without detections is a guess, and the guess gets worse
        each frame; when the object has stopped, left the beam or was never
        there, every coasted frame is a reported track on nothing.
    confirm_score, delete_score : float or None
        Wald's sequential probability ratio test on the track score (``None`` =
        off, the old behaviour; opt-in since 21 Dec 2026). ``score`` adds, per hit,
        ln(pd * N(y; 0, S) / clutter_density): how much better a real object
        explains the detection than a chance echo, so a hit inside a huge gate
        (large S: wide error bars, or a track right next to the radar) adds little,
        while M-of-N counts it as a full hit. A tentative track is confirmed only
        when, besides M of N hits, its score has reached ``confirm_score``, and is
        dropped as soon as its score falls below ``delete_score``. For a chance
        alpha of confirming a false track and beta of dropping a real one the
        thresholds are ln((1 - beta) / alpha) and ln(beta / (1 - alpha)): 13.7 and
        -2.3 for alpha = 1e-6, beta = 0.1 (Blackman & Popoli 1999, section 6.2).
        alpha and beta are design inputs, not measured error rates: they would be
        the real rates only if ``pd``, ``clutter_density`` and the error bars were
        exactly right. The score starts at ln(birth_density / clutter_density); a
        start below ``delete_score`` is refused (every track would die at birth).
    part_range, part_db : float or None, float
        Weak-part rule (``part_range=None`` = off, the old behaviour; opt-in). A
        walking person's limbs echo at almost the same place as the body but with
        their own Doppler (micro-Doppler) and much weaker, so merging (which asks
        for the same radial velocity) never joins them. The rule assumes that a
        much weaker echo that close belongs to the stronger one: a tentative track
        within ``part_range`` metres of a confirmed one whose echo is at least
        ``part_db`` dB weaker is not confirmed; of two confirmed tracks in that
        relation for ``merge_frames`` frames, the weaker is deleted. It applies
        only to tracks with angle; without it, equal range says nothing about the
        distance across the beam, so the rule does nothing.

        .. warning:: The assumption is wrong for two real objects side by side, and
           the weaker one is then lost. In simulation a walker passing 0.8 m aside
           with an 8-15 dB weaker echo keeps its own track in 73 % of frames
           instead of 100 %, a person 0.7 m from a car 66 % instead of 100 %. On
           the TI tuning recordings, objects with a labelled neighbour under 1 m
           away had their own track in 283 of 516 object-frames instead of 434.
           Do not use it where people walk close together or stand beside vehicles.

        On TI AWR1843 (docs/validation.md section 14) the three options together
        cut duplicates by 43 % and short-lived moving tracks off the labelled
        objects by 30 % (held-out); the bar asked for 40 % on both, so they stay
        off by default. That section's coverage score cannot see the loss above.
    """

    def __init__(
        self,
        sigma_a: float = 3.0,
        range_std: float = 1.0,
        angle_std_deg: float = 1.5,
        velocity_std: float = 0.3,
        gate: float = 11.34,
        confirm_hits: int = 3,
        max_misses: int = 3,
        cross_velocity_std: float = 15.0,
        *,
        confirm_window: int | None = 5,
        tentative_max_misses: int = 2,
        association: str = "gnn",
        motion="cv",
        turn_rate_std: float = 0.2,
        pd: float = 0.9,
        clutter_density: float = 1e-3,
        birth_density: float | None = None,
        use_angle: bool = True,
        jpda_max_hypotheses: int = 20000,
        keep_deleted: int = 1000,
        birth_exclusion_probability: float = 0.9999,
        second_order: bool = True,
        iterations: int = 10,
        frame: str = "radar",
        platform=None,
        ego_estimator: dict | None = None,
        target_height: float = 0.0,
        range_rate_check: float | None = None,
        range_rate_span: float = 0.4,
        merge_range: float | None = None,
        merge_velocity: float = 0.5,
        merge_frames: int = 5,
        sidelobe_db: float | None = None,
        sidelobe_velocity: float = 0.5,
        confirmed_first: bool = False,
        report_misses: int | None = None,
        iteration_guard: bool = True,
        confirm_score: float | None = None,
        delete_score: float | None = None,
        part_range: float | None = None,
        part_db: float = 6.0,
    ):
        self.sigma_a = sigma_a
        self.range_std, self.angle_std, self.velocity_std = range_std, math.radians(angle_std_deg), velocity_std
        self.R = np.diag([range_std**2, self.angle_std**2, velocity_std**2])
        self.gate = gate
        self.gate_probability = min(max(chi2_cdf(gate, 3), 1e-12), 1 - 1e-12)  # a huge gate = keep everything
        self._thr = {k: chi2_ppf(self.gate_probability, k) for k in (1, 2)}
        self._thr[3] = gate
        self._thr_ex_cache: dict[tuple[float, int], float] = {}  # see _exclusion_threshold
        self.confirm_hits = confirm_hits
        # None: no window (M hits at any time while alive; see the docstring)
        self.confirm_window = sys.maxsize if confirm_window is None else max(confirm_window, confirm_hits)
        self.tentative_max_misses = tentative_max_misses
        self.max_misses = max_misses
        self.cross_velocity_std = cross_velocity_std
        if association not in ("gnn", "jpda", "nn"):
            raise ValueError("association must be 'gnn', 'jpda' or 'nn'")
        self.association = association
        self.turn_rate_std = turn_rate_std
        self.imm = self._make_imm(motion)
        self.pd = pd
        self.clutter_density = clutter_density
        self.birth_density = clutter_density if birth_density is None else birth_density
        if delete_score is not None and math.log(self.birth_density / clutter_density) < delete_score:
            raise ValueError(
                "every new track would be deleted at birth: its starting score "
                "ln(birth_density / clutter_density) is below delete_score; raise birth_density or "
                "lower delete_score"
            )
        self.use_angle = use_angle
        self.jpda_max_hypotheses = jpda_max_hypotheses
        self.birth_exclusion_probability = birth_exclusion_probability
        self.second_order = second_order
        self.iterations = max(1, int(iterations))
        self.iteration_guard = bool(iteration_guard)
        if frame not in ("radar", "world"):
            raise ValueError("frame must be 'radar' or 'world'")
        self.frame, self.platform = frame, platform
        self.ego_estimator = dict(ego_estimator or {})
        self.target_height = float(target_height)
        self.range_rate_check = range_rate_check
        self.range_rate_span = float(range_rate_span)
        self.merge_range, self.merge_velocity = merge_range, float(merge_velocity)
        self.merge_frames = max(1, int(merge_frames))
        self.sidelobe_db, self.sidelobe_velocity = sidelobe_db, float(sidelobe_velocity)
        self.confirmed_first = bool(confirmed_first)
        self.report_misses = None if report_misses is None else max(0, int(report_misses))
        self.confirm_score = None if confirm_score is None else float(confirm_score)
        self.delete_score = None if delete_score is None else float(delete_score)
        self.part_range, self.part_db = (None if part_range is None else float(part_range)), float(part_db)
        self._together: dict[tuple[int, int], int] = {}  # (older id, younger id) -> frames moving together
        self.merged: list[tuple[int, int]] = []  # (kept id, removed id) of every merge
        self._ego = None  # world frame: the radar's EgoState at the current update
        self.last_ego_estimate = None  # world frame: the EgoVelocityEstimate of the last frame (if estimated)
        self.turn_warning_deg = 1.0  # deg/s of apparent turn before warning (see _check_unknown_turn)
        self._attitude_unknown, self._turn_warned, self._warned_no_own_speed = False, False, False
        self.tracks: list[Track] = []
        self.deleted_tracks: deque = deque(maxlen=keep_deleted)
        self.last_assignment: dict[int, int] = {}  # track id -> detection index (GNN / NN)
        self.last_beta: dict[int, dict[int, float]] = {}  # track id -> {det index (-1 = none): probability}
        self.last_update_choice: str | None = None  # guarded iterated update: which answer won (diagnostics)
        self._next_id = 1
        self._t: float | None = None

    def _make_imm(self, motion) -> IMM:
        if isinstance(motion, IMM):
            return motion
        if isinstance(motion, MotionModel):
            return IMM([motion])
        if motion == "cv":
            return IMM([ConstantVelocity(self.sigma_a)])
        if motion == "ct":
            return IMM([ConstantTurn(self.sigma_a, self.turn_rate_std)])
        if motion == "imm":
            return IMM([ConstantVelocity(self.sigma_a), ConstantTurn(self.sigma_a, self.turn_rate_std)])
        if motion == "adaptive":
            return IMM(
                [
                    ConstantVelocity(self.sigma_a / 30),
                    ConstantVelocity(self.sigma_a),
                    ConstantTurn(self.sigma_a / 3, self.turn_rate_std),
                ]
            )
        raise ValueError("motion must be 'cv', 'ct', 'imm', 'adaptive', a MotionModel or an IMM")

    @staticmethod
    def clutter_density_from(
        false_alarms_per_frame: float, max_range: float, fov_deg: float, max_velocity: float
    ) -> float:
        """Clutter density for false alarms spread evenly over ranges 0..max_range,
        azimuths +-fov_deg/2 and velocities +-max_velocity (per m x rad x m/s)."""
        return false_alarms_per_frame / (max_range * math.radians(fov_deg) * 2 * max_velocity)

    # ---- measurement plumbing --------------------------------------------
    def _comps(self, det: Detection) -> tuple:
        c = []
        if math.isfinite(det.range):
            c.append("r")
        if self.use_angle and math.isfinite(det.angle_deg):
            c.append("a")
        if math.isfinite(det.velocity):
            c.append("v")
        return tuple(c)

    @staticmethod
    def _z(det: Detection, comps) -> np.ndarray:
        vals = {"r": det.range, "a": math.radians(det.angle_deg), "v": det.velocity}
        return np.array([vals[c] for c in comps])

    def _r(self, det: Detection, comps) -> np.ndarray:
        """Measurement-noise covariance of one detection.

        Range and velocity: the detection's own ``range_std`` / ``velocity_std``
        when it has them, else the tracker's ``range_std`` / ``velocity_std``.
        Since 17 Dec 2026 the pipeline's values are realistic for real objects
        (``PipelineSettings(uncertainty_model="extended")``, the default): the
        per-peak precision (a few mm and mm/s on a strong echo, which matches a
        point target's scatter in simulation, ``tests/test_core_v2.py``) plus a
        floor of 0.35 m and 0.8 m/s for the frame-to-frame wander of a real
        object's echo, fitted against camera truth (docs/validation.md section 13:
        RMS of error / error bar 1.00 in range and 1.32 in Doppler on held-out
        recordings). Before that the pipeline gave only the per-peak values, up to
        a thousand times too optimistic on people (section 12); with them the
        iterated update ran away when fed ungated (now prevented by
        ``iteration_guard``). Detections made with ``uncertainty_model="crb"``
        still carry those small values: give them to the tracker only for point
        targets.
        Angle: always the tracker's ``angle_std_deg``. The pipeline's
        per-detection angle std is the estimator noise alone (~0.03 deg on a
        strong target) and leaves out what else turns a bearing (array
        calibration, the target moving across the beam during the dwell, a target
        bigger than a point); trusting it made the bench's street-scene track
        positions ~1.6x and 2-D velocities ~4x worse, so it is not used.
        """
        vs = det.velocity_std if det.velocity_std is not None and det.velocity_std > 0 else self.velocity_std
        rs = det.range_std if det.range_std is not None and det.range_std > 0 else self.range_std
        var = {"r": rs**2, "a": self.angle_std**2, "v": vs**2}
        if self._ego is not None and self._ego.cov_body is not None and math.isfinite(det.angle_deg):
            # world frame with an uncertain ego velocity: the Doppler we compare with the
            # track carries that uncertainty along this line of sight (u^T P u)
            th, el = math.radians(det.angle_deg), math.radians(det.elevation_deg or 0.0)
            u = np.array([math.sin(th) * math.cos(el), math.cos(th) * math.cos(el), math.sin(el)])
            var["v"] += float(u @ self._ego.cov_body @ u)
        return np.diag([var[c] for c in comps])

    def _mm(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """[r, theta, vr] and Jacobian: radar frame, or world frame seen from the moving radar."""
        if self._ego is None:
            return measurement_model(x)
        from .egomotion import world_measurement_model

        return world_measurement_model(x, self._ego, self.target_height)

    def _h(self, kind: str, x: np.ndarray, comps) -> tuple[np.ndarray, np.ndarray]:
        """Predicted measurement and Jacobian for the components ``comps``."""
        idx = _comp_index(kind, comps)
        if kind == "xy":
            z, h = self._mm(x)
            if self._ego is None and idx == [0, 1, 2]:  # all of r, a, v: z and h are already fresh arrays
                return z, h
            return z[idx], h[idx]
        return x[idx], np.eye(len(x))[idx]

    def _threshold(self, dof: int) -> float:
        return self._thr.get(dof) or chi2_ppf(self.gate_probability, dof)

    def _exclusion_threshold(self, excl: float, dof: int) -> float:
        """``chi2_ppf(excl, dof)`` (-1 when ``excl`` is not inside (0, 1)), remembered per (excl, dof).

        The inverse chi-square is ~200 bisection steps of an incomplete-gamma series; gating asks for the
        same few values for every track in every frame, so computing each once makes the tracker several
        times faster with exactly the same numbers.
        """
        key = (excl, dof)
        if key not in self._thr_ex_cache:
            self._thr_ex_cache[key] = chi2_ppf(excl, dof) if 0 < excl < 1 else -1.0
        return self._thr_ex_cache[key]

    # ---- filter steps -----------------------------------------------------
    def _predict_1d(self, tr: Track, dt: float) -> None:
        x, p = tr._xs[0], tr._ps[0]
        if tr.kind == "range":
            f = np.array([[1.0, dt], [0.0, 1.0]])
            tr._xs[0], tr._ps[0] = f @ x, f @ p @ f.T + _cv_q(dt, self.sigma_a)
        else:  # doppler: radial velocity is a random walk driven by acceleration
            tr._xs[0], tr._ps[0] = x, p + (self.sigma_a * dt) ** 2

    def _predict(self, tr: Track, dt: float) -> None:
        if dt <= 0:
            return
        if tr.kind != "xy":
            self._predict_1d(tr, dt)
        else:
            mu, pi = tr.model_probs, self.imm.transition
            n = len(mu)
            if n > 1:  # IMM mixing
                c = pi.T @ mu  # predicted model probabilities
                w = (pi * mu[:, None]) / np.maximum(c[None, :], 1e-300)  # w[i, j] = P(was i | now j)
                xs, ps = [], []
                for j in range(n):
                    x0 = sum(w[i, j] * tr._xs[i] for i in range(n))
                    p0 = sum(w[i, j] * (tr._ps[i] + np.outer(tr._xs[i] - x0, tr._xs[i] - x0)) for i in range(n))
                    xs.append(x0)
                    ps.append(p0)
                tr._xs, tr._ps = xs, ps
                tr.model_probs = c
            for j, m in enumerate(self.imm.models):
                tr._xs[j], tr._ps[j] = m.predict(tr._xs[j], tr._ps[j], dt)
        self._combine(tr)

    def _combine(self, tr: Track) -> None:
        if len(tr._xs) == 1:
            x, p = tr._xs[0], tr._ps[0]
        else:
            mu = tr.model_probs
            x = sum(m * xi for m, xi in zip(mu, tr._xs))
            p = sum(m * (pi + np.outer(xi - x, xi - x)) for m, xi, pi in zip(mu, tr._xs, tr._ps))
        tr.filter_state, tr.filter_cov = x, 0.5 * (p + p.T)
        if tr.kind == "xy":
            tr.state, tr.cov = x[:4].copy(), tr.filter_cov[:4, :4].copy()
        else:
            tr.state, tr.cov = np.full(4, np.nan), np.full((4, 4), np.nan)

    def _second_order(self, kind: str, x: np.ndarray, p: np.ndarray, comps):
        """Second-order EKF terms (Bar-Shalom et al. 2001, sec. 10.3.3).

        Radial velocity ``vr = (x vx + y vy) / r`` multiplies position by
        velocity. Right after a track starts, the velocity across the line of
        sight is uncertain by ~``cross_velocity_std`` m/s, and that uncertainty
        times the cross-range position uncertainty, divided by range, is often
        larger than the Doppler noise itself. A first-order EKF ignores this
        curvature and becomes overconfident (NEES ~4x too large in its first
        frames). The second-order filter adds the curvature's mean
        ``0.5 tr(Hess_i P)`` to the prediction and its spread
        ``0.5 tr(Hess_i P Hess_j P)`` to the innovation covariance.
        """
        n = len(x)
        hess = np.zeros((3, n, n))
        jac = _measurement_jacobian if self._ego is None else (lambda xx: self._mm(xx)[1])
        for k in range(4):
            e = np.zeros(n)
            e[k] = 1e-4 * max(1.0, abs(x[k]))
            hess[:, :, k] = (jac(x + e) - jac(x - e)) / (2 * e[k])
        idx = _comp_index("xy", comps)
        hess = hess[idx]
        hess = 0.5 * (hess + np.swapaxes(hess, 1, 2))
        hp = hess @ p
        bias = 0.5 * np.trace(hp, axis1=1, axis2=2)
        ds = 0.5 * np.einsum("iab,jba->ij", hp, hp)
        return bias, ds

    def _innov(self, kind: str, x: np.ndarray, p: np.ndarray, det: Detection, comps):
        zp, h = self._h(kind, x, comps)
        s = h @ p @ h.T + self._r(det, comps)
        if kind == "xy" and self.second_order:
            bias, ds = self._second_order(kind, x, p, comps)
            zp, s = zp + bias, s + ds
        y = self._z(det, comps) - zp
        if "a" in comps:
            k = comps.index("a")
            y[k] = _wrap(y[k])
        return y, h, s

    def _iterated_update(self, x: np.ndarray, p: np.ndarray, det: Detection, comps):
        """Iterated EKF update (Bar-Shalom et al. 2001, ch. 10; Bell & Cathey 1993).

        The plain EKF draws the tangent of ``h`` at the *predicted* state and
        jumps along it. Radial velocity ``vr = (x vx + y vy) / r`` is strongly
        curved there while the cross-range velocity is still unknown: the jump
        also moves the position sideways, which turns the line of sight, so the
        updated track's own ``vr`` no longer equals the Doppler it was just given
        (off by ~0.1 m/s on a 3 mm/s measurement in the first frames). Iterating
        re-draws the tangent at the updated state until the state stops moving
        (Gauss-Newton on prediction misfit + measurement misfit), so the track
        agrees with a precise Doppler measurement instead of with a straight-line
        approximation of it. Each pass:

            H_i = dh/dx at x_i,   K_i = P H_i^T (H_i P H_i^T + R)^-1
            x_{i+1} = x + K_i (z - h(x_i) - H_i (x - x_i))

        (the first pass is exactly the plain EKF). No second-order terms here:
        they describe how the *prediction* spreads through the curvature, which
        the gate and the likelihood still use, while the iteration follows the
        curvature itself. Returns ``(x_new, K, H, R)`` of the last pass.

        **Divergence guard** (``iteration_guard=True``, the default since 17 Dec 2026). Gauss-Newton
        is only guaranteed to improve when the curve is close to straight over the step. When the
        measurement is told to be far more precise than the prediction (a tiny ``R``) and the
        measurement disagrees with the prediction, a full step can overshoot, the next tangent is
        drawn somewhere worse, and the passes run away (section 12 of docs/validation.md: tens of
        metres). The guard is a backtracking line search (Skoglund, Hendeby and Axehill 2015; Nocedal
        and Wright ch. 3): each pass is kept only if it lowers the cost the update minimises,
        ``(x - x_pred)^T P^-1 (x - x_pred) + (z - h(x))^T R^-1 (z - h(x))``; otherwise the step is
        halved up to 8 times, and if none of these lowers the cost the iteration stops where it is.
        Finally the answer with the lowest cost wins among the guarded passes, the plain EKF (the
        first full pass) and, whenever the guard damped or refused a step, the unguarded passes (a sanity cap: the
        guard never ends worse, in cost, than either old answer). The gain, Jacobian and covariance
        returned are those of the winning answer, so the covariance matches the state. When the passes
        behave (the normal case) every full step lowers the cost and the result is exactly the
        unguarded one (a pass may leave the cost unchanged to within 1e-10 relative, the rounding of a
        converged step).
        """
        z, r = self._z(det, comps), self._r(det, comps)
        ia = comps.index("a") if "a" in comps else None
        if not self.iteration_guard:
            xi, k, h, _ = self._gauss_newton(x, p, z, r, comps, ia, None)
            return self._finish_update(xi, x, p, r, k, h, comps, plain=False)
        cost = self._update_cost(x, p, z, r, comps, ia)
        xg, kg, hg, acted = self._gauss_newton(x, p, z, r, comps, ia, cost)
        # Candidates, in order of preference on a tie: the guarded passes, the plain EKF (the first full
        # pass from the prediction) and, whenever the guard damped or refused a step, the unguarded passes
        # too (damped passes can stall above where the full passes would have gone, and a line search that
        # gives up after 8 halvings stops early). The one with the lowest cost wins, so the guard never
        # ends worse, in cost, than either of the old answers.
        zp, h0 = self._h("xy", x, comps)
        y0 = z - zp
        if ia is not None:
            y0[ia] = _wrap(y0[ia])
        k0 = p @ h0.T @ np.linalg.inv(h0 @ p @ h0.T + r)
        x0 = x + k0 @ y0
        cands = [(cost(xg), 0, xg, kg, hg, False), (cost(x0), 1, x0, k0, h0, True)]
        if acted:
            xu, ku, hu, _ = self._gauss_newton(x, p, z, r, comps, ia, None)
            cands.append((cost(xu), 2, xu, ku, hu, False))
        _, which, xi, k, h, plain = min(cands, key=lambda c: (c[0], c[1]))
        self.last_update_choice = ("guarded", "plain", "unguarded")[which]  # diagnostics
        return self._finish_update(xi, x, p, r, k, h, comps, plain=plain)

    def _gauss_newton(self, x, p, z, r, comps, ia, cost):
        """The iterated-update passes from the prediction ``x``. ``cost`` None: the plain (unguarded)
        passes; else each pass goes through :meth:`_line_search`. Returns ``(x, K, H, acted)`` of the
        last accepted pass (``acted``: the line search damped a step or found none that lowers the cost)."""
        xi, k, h, acted = x, None, None, False
        j_cur = cost(x) if cost is not None else None
        for _ in range(self.iterations):
            zp, hh = self._h("xy", xi, comps)
            y = z - zp - hh @ (x - xi)
            if ia is not None:
                y[ia] = _wrap(y[ia])
            kk = p @ hh.T @ np.linalg.inv(hh @ p @ hh.T + r)
            xn = x + kk @ y
            converged = float(np.abs(xn - xi).max()) < 1e-9 * (1.0 + float(np.abs(xn).max()))
            if cost is not None and not converged:
                xs, j_new = self._line_search(cost, xi, xn, j_cur)
                if xs is None:  # no step along this direction lowers the cost: stop here
                    acted = True
                    break
                if xs is not xn:  # a damped step: the gain of this pass does not describe it
                    acted = True
                    hh = self._h("xy", xs, comps)[1]
                    kk = p @ hh.T @ np.linalg.inv(hh @ p @ hh.T + r)
                xn, j_cur = xs, j_new
            xi, k, h = xn, kk, hh
            if converged:
                break
        if k is None:  # not one pass accepted: the state stays at the prediction
            h = self._h("xy", x, comps)[1]
            k = p @ h.T @ np.linalg.inv(h @ p @ h.T + r)
        return xi, k, h, acted

    def _finish_update(self, xi, x, p, r, k, h, comps, plain: bool):
        """``(x_new, K, H, R)`` for the covariance update. With second-order terms, gain and covariance
        use R + the curvature spread at the linearisation point: the prediction ``x`` for the plain-EKF
        answer (the pass that produced it), the final state otherwise."""
        if self.second_order:
            at = x if plain else xi
            h = self._h("xy", at, comps)[1]
            r = r + self._second_order("xy", at, p, comps)[1]
            k = p @ h.T @ np.linalg.inv(h @ p @ h.T + r)
        return xi, k, h, r

    def _update_cost(self, x, p, z, r, comps, ia):
        """The cost the iterated update minimises (a function of the candidate state ``xx``):
        ``(xx - x)^T P^-1 (xx - x) + (z - h(xx))^T R^-1 (z - h(xx))``, angle residual wrapped. The first
        term says how far ``xx`` is from the prediction in units of its uncertainty, the second how far
        the measurement it predicts is from the one received, in units of the measurement noise."""
        try:
            p_inv = np.linalg.inv(p)
        except np.linalg.LinAlgError:
            p_inv = np.linalg.pinv(p)
        r_inv = np.linalg.inv(r)

        def cost(xx):
            y = z - self._h("xy", xx, comps)[0]
            if ia is not None:
                y[ia] = _wrap(y[ia])
            dx = xx - x
            return float(dx @ p_inv @ dx + y @ r_inv @ y)

        return cost

    @staticmethod
    def _line_search(cost, xi, xn, j_cur, halvings: int = 8):
        """Backtracking line search on one Gauss-Newton step ``xi -> xn``: the full step if it does not
        raise the cost (beyond 1e-10 relative, rounding), else the step halved up to ``halvings`` times;
        ``(None, j_cur)`` if none qualifies."""
        d = xn - xi
        alpha = 1.0
        slack = 1e-10 * max(1.0, abs(j_cur))  # rounding: a converging step may "raise" the cost by an ulp
        for _ in range(halvings + 1):
            xc = xn if alpha == 1.0 else xi + alpha * d
            jc = cost(xc)
            if jc <= j_cur + slack:
                return xc, jc
            alpha *= 0.5
        return None, j_cur

    def _usable(self, tr: Track, det_comps) -> tuple:
        return tuple(c for c in _KIND_COMPS[tr.kind] if c in det_comps)

    def _update_track(self, tr: Track, items: list, beta0: float = 0.0) -> None:
        """Kalman (one detection, beta0 = 0) or PDA (weights) update of every model.

        ``items``: list of (beta, det, comps) with a common ``comps``.
        """
        n = len(tr._xs)
        lik = np.zeros(n)
        pdpg = self.pd * self.gate_probability
        for j in range(n):
            x, p = tr._xs[j], tr._ps[j]
            ys, h, s = [], None, None
            for beta, det, comps in items:
                y, h, s = self._innov(tr.kind, x, p, det, comps)
                ys.append(y)
            s_inv = np.linalg.inv(s)
            k = p @ h.T @ s_inv
            r = s - h @ p @ h.T
            if len(items) == 1 and beta0 == 0.0:
                y = ys[0]
                lik[j] = _gauss(float(y @ s_inv @ y), s)  # how well the prediction foresaw it
                if tr.kind == "xy" and self.iterations > 1:
                    tr._xs[j], k, h, r = self._iterated_update(x, p, items[0][1], items[0][2])
                else:
                    tr._xs[j] = x + k @ y
                i_kh = np.eye(len(x)) - k @ h
                tr._ps[j] = i_kh @ p @ i_kh.T + k @ r @ k.T  # Joseph form: stays symmetric/positive
            else:
                betas = np.array([b for b, _, _ in items])
                yc = sum(b * y for b, y in zip(betas, ys))
                spread = sum(b * np.outer(y, y) for b, y in zip(betas, ys)) - np.outer(yc, yc)
                tr._xs[j] = x + k @ yc
                pc = p - k @ s @ k.T
                tr._ps[j] = beta0 * p + (1 - beta0) * pc + k @ spread @ k.T
                lik[j] = (1 - pdpg) + self.pd / self.clutter_density * sum(_gauss(float(y @ s_inv @ y), s) for y in ys)
            tr._ps[j] = 0.5 * (tr._ps[j] + tr._ps[j].T)
        if n > 1:
            mu = tr.model_probs * lik
            tr.model_probs = mu / mu.sum() if mu.sum() > 0 else tr.model_probs
        self._combine(tr)

    def _new_track(self, det: Detection, t: float) -> Track:
        comps = self._comps(det)
        if "r" in comps and "a" in comps:
            kind = "xy"
        elif "r" in comps:
            kind = "range"
        else:
            kind = "doppler"
        v = det.velocity if math.isfinite(det.velocity) else 0.0
        rv = self._r(det, ("v",))[0, 0] if math.isfinite(det.velocity) else 100.0**2
        if kind == "xy":
            r, th = det.range, math.radians(det.angle_deg)
            u = np.array([math.sin(th), math.cos(th)])  # line-of-sight unit vector
            w = np.array([math.cos(th), -math.sin(th)])  # across line of sight
            x = np.array([r * u[0], r * u[1], v * u[0], v * u[1], 0.0])
            j = np.column_stack([u, r * w])  # d(x,y)/d(r,theta)
            b = np.column_stack([u, w])
            p = np.zeros((5, 5))
            p[:2, :2] = j @ np.diag([self.range_std**2, self.angle_std**2]) @ j.T
            p[2:4, 2:4] = b @ np.diag([rv, self.cross_velocity_std**2]) @ b.T
            if self._ego is not None:
                x, p = self._world_start(det, r, u, v, rv, j)
            p[4, 4] = self.turn_rate_std**2 if self.imm.uses_turn_rate else 0.0
            n = len(self.imm.models)
            xs, ps, mu = [x.copy() for _ in range(n)], [p.copy() for _ in range(n)], self.imm.initial_probs.copy()
        elif kind == "range":
            xs, ps, mu = [np.array([det.range, v])], [np.diag([self.range_std**2, rv])], np.ones(1)
        else:
            xs, ps, mu = [np.array([v])], [np.array([[rv]])], np.ones(1)
        tr = Track(
            self._next_id,
            np.full(4, np.nan),
            np.full((4, 4), np.nan),
            kind=kind,
            born=t,
            score=math.log(self.birth_density / self._clutter_at(det)),
            model_probs=mu,
            window=[True],
        )
        if kind == "xy" and self._ego is not None:
            tr.frame, tr.ego = "world", self._ego
        tr._xs, tr._ps = xs, ps
        self._combine(tr)
        self._record(tr, det, t)
        if (
            self.confirm_hits <= 1
            and self._range_rate_ok(tr)
            and (self.confirm_score is None or tr.score >= self.confirm_score)
            and not any(o.confirmed and self._weak_part_of(o, tr) for o in self.tracks)
        ):
            self._confirm(tr, t)
        self._next_id += 1
        return tr

    def _world_start(self, det: Detection, r, u, v, rv, j):
        """World-frame start of a track: position = radar + range along the line of
        sight; velocity = the ego-compensated (ground) radial velocity along the line
        of sight, the part across it 0 +- cross_velocity_std (in the WORLD, so a
        parked car starts near 0, not at minus the radar's speed)."""
        eg = self._ego
        rot = np.eye(3) if eg.rotation is None else eg.rotation
        pos = np.zeros(3) if eg.position is None else eg.position
        u3 = rot @ np.array([u[0], u[1], 0.0])
        uw = u3[:2] / max(np.linalg.norm(u3[:2]), 1e-9)
        ww = np.array([uw[1], -uw[0]])
        rv_ego = 0.0
        if eg.cov_body is not None:
            ub = np.array([u[0], u[1], 0.0])
            rv_ego = float(ub @ eg.cov_body @ ub)
        vg = v + float(np.array([u[0], u[1], 0.0]) @ eg.velocity_body)  # ground radial velocity
        x = np.array([pos[0] + r * u3[0], pos[1] + r * u3[1], vg * uw[0], vg * uw[1], 0.0])
        p = np.zeros((5, 5))
        r2 = rot[:2, :2]
        p[:2, :2] = r2 @ j @ np.diag([self.range_std**2, self.angle_std**2]) @ j.T @ r2.T
        bw = np.column_stack([uw, ww])
        p[2:4, 2:4] = bw @ np.diag([rv + rv_ego, self.cross_velocity_std**2]) @ bw.T
        return x, p

    def _resolve_ego(self, ego, dets, t: float):
        """World frame: the radar's EgoState at time ``t`` (see ``frame`` in the class notes)."""
        from .egomotion import EgoState, as_ego_state, estimate_ego_velocity

        prev = self._ego
        dt = 0.0 if self._t is None else t - self._t
        src = ego if ego is not None else self.platform
        self.last_ego_estimate = None
        if src is None or (isinstance(src, str) and src == "estimate"):
            est = estimate_ego_velocity(dets, **{"dims": 2, **self.ego_estimator})
            self.last_ego_estimate = est
            if est.ok:
                new = EgoState(est.velocity, None, None, est.cov, t)
            elif prev is not None:  # hold the last velocity, uncertainty grows like the targets'
                grow = (self.sigma_a * dt) ** 2 * np.diag([1.0, 1.0, 0.0])
                new = EgoState(
                    prev.velocity_body, None, None, (prev.cov_body if prev.cov_body is not None else 0) + grow, t
                )
            else:
                new = EgoState(np.zeros(3), None, None, np.diag([100.0, 100.0, 0.0]), t)
                self._warn_no_own_speed(dets, est)
        else:
            new = as_ego_state(src, t)
            new = EgoState(new.velocity_body, new.rotation, new.position, new.cov_body, t)
        if new.rotation is None:
            self._attitude_unknown = True
            new.rotation = np.eye(3) if prev is None or prev.rotation is None else prev.rotation
        if new.position is None:  # dead reckoning (trapezoid rule on the world velocity)
            if prev is None or prev.position is None:
                new.position = np.zeros(3)
            else:
                new.position = prev.position + 0.5 * (prev.velocity_world + new.velocity_world) * dt
        return new

    def _warn_no_own_speed(self, dets, est) -> None:
        """Say once that the radar's own speed could not be estimated: until it is, the radar is taken to stand still."""
        if self._warned_no_own_speed or len(dets) < 3:
            return
        import warnings

        self._warned_no_own_speed = True
        why = est.quality.replace("_", " ")
        if est.quality == "poor_geometry":
            why = (
                "its error came out above the limit (max_std). The detections' error bars are the usual cause: the pipeline "
                "widens them for people and cars, whose parts move, which fixed objects do not need. Try "
                "PipelineSettings(static_clutter_removal=False, velocity_std_floor=0, range_std_floor=0)"
            )
        warnings.warn(
            f"the radar's own speed could not be estimated from {len(dets)} detections, so it is taken as 0 for now: {why}",
            stacklevel=4,
        )

    def _check_unknown_turn(self) -> None:
        """Warn once if the radar seems to turn while its attitude is unknown.

        Doppler gives the radar's velocity in its OWN frame, and a radar looking
        forward from a turning car sees that velocity along its boresight all the
        time, so the turn is invisible to it. Without a heading the tracker holds
        the old one: the "world" frame then turns with the radar, and every parked
        object seems to circle the radar at ``omega * r`` across the line of sight
        while its ground radial velocity stays ~0. That is the symptom checked:
        at least 3 mature tracks (>= 10 frames) with ground radial velocity under
        0.3 m/s whose across-line-of-sight ground velocity / range, the apparent
        turn rate, shares one sign and has a median above ``turn_warning_deg`` deg/s.
        """
        rates = []
        for tr in self.tracks:
            if not (tr.confirmed and tr.kind == "xy" and tr.frame == "world" and tr.age >= 10):
                continue
            p = np.zeros(3) if tr.ego is None or tr.ego.position is None else tr.ego.position
            d = np.asarray(tr.state[:2], float) - p[:2]
            r = float(np.linalg.norm(d))
            if r < 1.0 or abs(tr.ground_radial_velocity) > 0.3:
                continue
            rates.append(float(d[0] * tr.state[3] - d[1] * tr.state[2]) / r**2)  # rad/s, CCW positive
        if len(rates) < 3:
            return
        rates = np.array(rates)
        med = float(np.median(rates))
        if abs(math.degrees(med)) > self.turn_warning_deg and np.mean(np.sign(rates) == np.sign(med)) > 0.8:
            import warnings

            self._turn_warned = True
            warnings.warn(
                f"Tracker(frame='world'): parked objects appear to circle the radar at "
                f"{math.degrees(med):.1f} deg/s, so the radar is probably turning, but no attitude was "
                "given: the world frame turns with the radar and ground velocities come out rotated. "
                "Pass a Platform, or an EgoState with the heading (e.g. from a yaw-rate gyro), when the "
                "radar turns.",
                RuntimeWarning,
                stacklevel=3,
            )

    def _record(self, tr: Track, det: Detection, t: float) -> None:
        """Keep the raw range and Doppler of a hit, for the range-rate test (tentative tracks only), and
        the track's running echo power."""
        if det.power is not None and det.power > 0:
            p_db = 10 * math.log10(det.power)
            tr._power_db = p_db if not math.isfinite(tr._power_db) else 0.7 * tr._power_db + 0.3 * p_db
        if self.range_rate_check is None or tr.confirmed:
            if tr._meas:
                tr._meas = []
            return
        rs = det.range_std if det.range_std is not None and det.range_std > 0 else self.range_std
        tr._meas.append((t, det.range, det.velocity, rs))

    def range_rate_consistency(self, tr: Track) -> tuple[float, float, float] | None:
        """(range slope, mean Doppler, 1-sigma of the slope), m/s, from a tentative track's hits so far,
        or None with fewer than 3 hits that carry range and Doppler. (Hits are kept only while the
        track is tentative and ``range_rate_check`` is on.)"""
        m = np.array(tr._meas, float).reshape(-1, 4)
        m = m[np.isfinite(m[:, 1]) & np.isfinite(m[:, 2])]
        if len(m) < 3 or m[-1, 0] <= m[0, 0]:
            return None
        # weighted least-squares line through the ranges (weight 1 / range variance: a detection whose range
        # is poorly known, e.g. at the edge of the range axis, barely counts)
        w = 1.0 / np.maximum(m[:, 3], 1e-6) ** 2
        t = m[:, 0] - np.average(m[:, 0], weights=w)
        stt = float(np.sum(w * t * t))
        if stt <= 0:
            return None
        r = m[:, 1] - np.average(m[:, 1], weights=w)
        slope = float(np.sum(w * t * r) / stt)
        # scale by the reduced chi-square when the ranges scatter more than their uncertainties say
        # (an extended object's echo centre jitters by more than one echo's measurement error)
        chi2 = float(np.sum(w * (r - slope * t) ** 2)) / (len(m) - 2)
        return slope, float(np.average(m[:, 2], weights=w)), float(math.sqrt(max(chi2, 1.0) / stt))

    def _range_rate_ok(self, tr: Track) -> bool:
        """True when the range-rate test is off, cannot apply, or passes; False to keep waiting."""
        if self.range_rate_check is None:
            return True
        if not tr._meas or not all(math.isfinite(x[1]) and math.isfinite(x[2]) for x in tr._meas[:1]):
            return True
        c = self.range_rate_consistency(tr)
        if c is None or tr._meas[-1][0] - tr._meas[0][0] < self.range_rate_span:
            return False
        slope, vel, sigma = c
        return abs(slope - vel) <= self.range_rate_check + 3.0 * sigma

    def _sidelobes(self, dets) -> set[int]:
        """Indices of detections much weaker than another detection at the same Doppler (see ``sidelobe_db``)."""
        v = np.array([d.velocity for d in dets], float)
        p = np.array([d.power for d in dets], float)
        out = set()
        if len(dets) < 2:
            return out
        ratio = 10 ** (self.sidelobe_db / 10)
        for i in range(len(dets)):
            if not (math.isfinite(v[i]) and p[i] > 0):
                continue
            same = np.abs(v - v[i]) <= self.sidelobe_velocity
            if np.any(same & (p > ratio * p[i])):
                out.add(i)
        return out

    def _together_with(self, a: Track, b: Track) -> bool:
        """Are two tracks close enough in position and radial velocity to be parts of one object?"""
        if a.kind == "xy" and b.kind == "xy":
            dist = float(np.hypot(*(np.asarray(a.state[:2]) - np.asarray(b.state[:2]))))
            # with angle the full 2-D velocity is known: a car crossing past parked cars has the same
            # (near-zero) radial velocity as they do, but not the same velocity
            if float(np.hypot(*(np.asarray(a.state[2:4]) - np.asarray(b.state[2:4])))) > 2 * self.merge_velocity:
                return False
        elif a.kind != "doppler" and b.kind != "doppler":
            dist = abs(a.range - b.range)
        else:
            return False
        return dist <= self.merge_range and abs(a.radial_velocity - b.radial_velocity) <= self.merge_velocity

    @staticmethod
    def _stronger(a: Track, b: Track) -> bool:
        """Is a's echo at least as strong as b's (the main body of an object, not a weaker part)?"""
        pa, pb = a._power_db, b._power_db
        if not (math.isfinite(pa) and math.isfinite(pb)):
            return (a.born, a.id) <= (b.born, b.id)  # unknown power: the older one
        return pa >= pb

    def _weak_part_of(self, a: Track, b: Track) -> bool:
        """Is ``b`` a much weaker echo within ``part_range`` of ``a``, whatever its Doppler? (Never without angle.)"""
        # only with angle: at equal range two objects can be many metres apart across the beam
        if self.part_range is None or a.kind != "xy" or b.kind != "xy":
            return False
        dist = float(np.hypot(*(np.asarray(a.state[:2]) - np.asarray(b.state[:2]))))
        pa, pb = a._power_db, b._power_db
        return dist <= self.part_range and math.isfinite(pa) and math.isfinite(pb) and pa - pb >= self.part_db

    def _part_of_confirmed(self, tr: Track) -> bool:
        """With merging on: a tentative track moving with a confirmed one is a part of that object, not a
        new one. If the confirmed one has the stronger echo, the tentative one is not confirmed (it is
        reported only if that track ends). If the tentative one is stronger, it is the object's main
        echo: it is confirmed and the weaker confirmed partners are deleted (a hand-over)."""
        if any(o.confirmed and o is not tr and self._weak_part_of(o, tr) for o in self.tracks):
            return True
        if self.merge_range is None:
            return False
        partners = [o for o in self.tracks if o.confirmed and o is not tr and self._together_with(o, tr)]
        if any(self._stronger(o, tr) for o in partners):
            return True
        if partners:
            self._remove([(tr.id, o.id) for o in partners])
        return False

    def _remove(self, pairs) -> None:
        """Delete the second track of each (kept id, removed id) pair, recording the merge."""
        gone = {b for _, b in pairs}
        self.merged.extend(pairs)
        for tr in self.tracks:
            if tr.id in gone and tr.status != "deleted":
                tr.status = "deleted"
                self.deleted_tracks.append(tr)
        self._pending_removal = getattr(self, "_pending_removal", set()) | gone

    def _merge_extended(self) -> None:
        """Of two confirmed tracks that have moved together for ``merge_frames`` frames, delete the one
        with the weaker echo (see ``merge_range``)."""
        conf = sorted((tr for tr in self.tracks if tr.confirmed), key=lambda tr: (tr.born, tr.id))
        seen, pairs, gone = {}, [], set()
        for i, a in enumerate(conf):
            for b in conf[i + 1 :]:
                if a.id in gone or b.id in gone:
                    continue
                key = (a.id, b.id)
                if (
                    (self.merge_range is not None and self._together_with(a, b))
                    or self._weak_part_of(a, b)
                    or self._weak_part_of(b, a)
                ):
                    seen[key] = self._together.get(key, 0) + 1
                    if seen[key] >= self.merge_frames:
                        keep, drop = (a, b) if self._stronger(a, b) else (b, a)
                        gone.add(drop.id)
                        pairs.append((keep.id, drop.id))
        self._together = {k: v for k, v in seen.items() if k[0] not in gone and k[1] not in gone}
        if pairs:
            self._remove(pairs)

    def _clutter_at(self, det: Detection) -> float:
        """False-alarm density where ``det`` lies (for the track score)."""
        return self.clutter_density

    def _met_m_of_n(self, tr: Track) -> bool:
        return sum(tr.window[: self.confirm_window]) >= self.confirm_hits

    def _evidence_enough(self, tr: Track) -> bool:
        """Has a tentative track shown enough to be reported (before the range-rate and part-of tests)?"""
        if self.confirm_score is not None and tr.score < self.confirm_score:
            return False
        return sum(tr.window) >= self.confirm_hits

    def _tentative_dead(self, tr: Track) -> bool:
        """Should a tentative track be dropped this frame?"""
        if self.delete_score is not None and tr.score < self.delete_score:
            return True
        if self._met_m_of_n(tr):
            # met M of N and waits only for the range-rate test (or for the confirmed track it
            # moves with to end): it has shown it persists, so it ends like a confirmed track
            return tr.misses > self.max_misses
        left = max(self.confirm_window - len(tr.window), 0)
        return (
            tr.misses >= self.tentative_max_misses or sum(tr.window[: self.confirm_window]) + left < self.confirm_hits
        )

    def _confirm(self, tr: Track, t: float) -> None:
        tr.confirmed, tr.status, tr.confirmed_at = True, "confirmed", t

    # ---- association --------------------------------------------------------
    def _gate_all(self, dets, det_comps):
        """Mahalanobis gating of every (track, detection) pair.

        The prediction, Jacobian and ``H P H^T`` are computed once per track and
        all detections are tested in one batched solve (the batching idea is
        perf-engineer's). Returns ``{(ti, di): (d2, dof, comps, S)}`` for pairs
        inside the gate, and stores pairs inside the wider birth-exclusion gate in
        ``self._near``.
        """
        gated, self._near = {}, set()
        groups: dict[tuple, list[int]] = {}
        for di, c in enumerate(det_comps):
            groups.setdefault(c, []).append(di)
        zcache, rcache = {}, {}
        excl = self.birth_exclusion_probability
        for ti, tr in enumerate(self.tracks):
            for dcomps, idx in groups.items():
                comps = self._usable(tr, dcomps)
                if not comps:
                    continue
                key = (dcomps, comps)
                if key not in zcache:
                    zcache[key] = np.array([self._z(dets[i], comps) for i in idx])
                    rcache[key] = np.array([self._r(dets[i], comps) for i in idx])
                # IMM: a detection is in the gate if ANY model's prediction accepts it.
                # Gating on the combined estimate alone would reject the first detection
                # of a turn while the straight-line model still dominates, so the turn
                # model would never get the evidence it needs to take over.
                cands = [(tr.filter_state, tr.filter_cov)]
                if len(tr._xs) > 1:
                    cands += list(zip(tr._xs, tr._ps))
                d2, ss = None, None
                for xc, pc in cands:
                    zp, h = self._h(tr.kind, xc, comps)
                    hph = h @ pc @ h.T
                    if tr.kind == "xy" and self.second_order:
                        bias, ds = self._second_order(tr.kind, xc, pc, comps)
                        zp, hph = zp + bias, hph + ds
                    y = zcache[key] - zp
                    if "a" in comps:
                        k = comps.index("a")
                        y[:, k] = (y[:, k] + math.pi) % (2 * math.pi) - math.pi
                    sc = hph[None] + rcache[key]
                    dc = np.einsum("di,di->d", y, np.linalg.solve(sc, y[..., None])[..., 0])
                    if d2 is None:
                        d2, ss = dc, sc
                    else:
                        better = dc < d2
                        d2, ss = np.where(better, dc, d2), np.where(better[:, None, None], sc, ss)
                dof = len(comps)
                thr = self._threshold(dof)
                thr_ex = self._exclusion_threshold(excl, dof)
                for row in np.flatnonzero(d2 < max(thr, thr_ex)):
                    i = idx[row]
                    if d2[row] < thr:
                        gated[(ti, i)] = (float(d2[row]), dof, comps, ss[row])
                    if d2[row] < thr_ex:
                        self._near.add((ti, i))
        return gated

    def _assign_gnn(self, gated, n_t, n_d) -> list[tuple[int, int]]:
        from .bench import assign_min_cost as _assign  # Hungarian (SciPy if installed, else NumPy)

        if not gated:
            return []
        big = 1e9
        cost = np.full((n_t, n_d + n_t), big)
        for (ti, di), (d2, dof, _, _) in gated.items():
            cost[ti, di] = d2 - self._threshold(dof)  # < 0: better than leaving the track unassigned
        cost[np.arange(n_t), n_d + np.arange(n_t)] = 0.0
        return [(ti, di) for ti, di in _assign(cost) if di < n_d and cost[ti, di] < big / 2]

    def _assign_by_priority(self, gated, n_d) -> list[tuple[int, int]]:
        """Confirmed tracks are assigned first; the other tracks share the detections left over."""
        pairs = []
        for group in (
            [ti for ti, tr in enumerate(self.tracks) if tr.confirmed],
            [ti for ti, tr in enumerate(self.tracks) if not tr.confirmed],
        ):
            taken = {di for _, di in pairs}
            pos = {ti: a for a, ti in enumerate(group)}
            sub = {(pos[ti], di): v for (ti, di), v in gated.items() if ti in pos and di not in taken}
            if not sub:
                continue
            got = self._assign_gnn(sub, len(group), n_d) if self.association == "gnn" else self._assign_nn(sub)
            pairs += [(group[a], di) for a, di in got]
        return pairs

    @staticmethod
    def _assign_nn(gated) -> list[tuple[int, int]]:
        out, used_t, used_d = [], set(), set()
        for (ti, di), v in sorted(gated.items(), key=lambda kv: kv[1][0]):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            out.append((ti, di))
        return out

    def jpda_weights(self, lik: np.ndarray) -> np.ndarray:
        """Association probabilities for one cluster.

        ``lik[t, j]`` = Pd N(y_tj; 0, S_t) / clutter_density for gated pairs, 0
        otherwise. Each joint event assigns every track one detection or none,
        no detection twice; its weight is the product of ``lik`` over assigned
        pairs times ``1 - Pd Pg`` per unassigned track (Bar-Shalom et al. 2001,
        sec. 6.2; parametric JPDA). Returns ``beta`` (n_t, n_d + 1) with the
        last column = probability that the track had no detection.
        """
        n_t, n_d = lik.shape
        miss = 1.0 - self.pd * self.gate_probability
        beta = np.zeros((n_t, n_d + 1))
        cand = [[j for j in range(n_d) if lik[t, j] > 0] for t in range(n_t)]
        n_events = 1
        for c in cand:
            n_events *= len(c) + 1
        if n_events <= self.jpda_max_hypotheses:
            total = 0.0
            assign = [-1] * n_t

            def rec(t, used, w):
                nonlocal total
                if t == n_t:
                    total += w
                    for tt, j in enumerate(assign):
                        beta[tt, j if j >= 0 else n_d] += w
                    return
                assign[t] = -1
                rec(t + 1, used, w * miss)
                for j in cand[t]:
                    if j not in used:
                        assign[t] = j
                        used.add(j)
                        rec(t + 1, used, w * lik[t, j])
                        used.discard(j)
                assign[t] = -1

            rec(0, set(), 1.0)
            return beta / total if total > 0 else beta
        # cheap JPDA (Fitzgerald 1985) for very large clusters
        st, sj = lik.sum(axis=1), lik.sum(axis=0)
        g = lik / np.maximum(st[:, None] + sj[None, :] - lik + miss, 1e-300)
        beta[:, :n_d] = g
        beta[:, n_d] = np.maximum(1 - g.sum(axis=1), 0)
        return beta / beta.sum(axis=1, keepdims=True)

    def _associate_jpda(self, gated, dets, t):
        """Cluster, weigh, update. Returns (hit track indices, total weight per detection)."""
        # each track keeps only detections with its most common component set
        by_t: dict[int, list[int]] = {}
        for (ti, di), v in gated.items():
            by_t.setdefault(ti, []).append(di)
        for ti, dis in by_t.items():
            sets = [gated[(ti, d)][2] for d in dis]
            best = max(set(sets), key=lambda c: (sets.count(c), len(c)))
            by_t[ti] = [d for d in dis if gated[(ti, d)][2] == best]
        # clusters: connected components of the gate graph
        parent = {}

        def find(a):
            while parent.setdefault(a, a) != a:
                a = parent[a]
            return a

        for ti, dis in by_t.items():
            for di in dis:
                parent[find(("t", ti))] = find(("d", di))
        clusters: dict = {}
        for ti in by_t:
            clusters.setdefault(find(("t", ti)), []).append(ti)
        det_weight = np.zeros(len(dets))
        hits = set()
        for tis in clusters.values():
            djs = sorted({d for ti in tis for d in by_t[ti]})
            lik = np.zeros((len(tis), len(djs)))
            for a, ti in enumerate(tis):
                for b, di in enumerate(djs):
                    if di in by_t[ti]:
                        d2, _, _, s = gated[(ti, di)]
                        lik[a, b] = self.pd * _gauss(d2, s) / self.clutter_density
            beta = self.jpda_weights(lik)
            for a, ti in enumerate(tis):
                tr = self.tracks[ti]
                items = [(beta[a, b], dets[di], gated[(ti, di)][2]) for b, di in enumerate(djs) if di in by_t[ti]]
                self.last_beta[tr.id] = {di: float(beta[a, b]) for b, di in enumerate(djs) if di in by_t[ti]}
                self.last_beta[tr.id][-1] = float(beta[a, -1])
                for b, di in enumerate(djs):
                    det_weight[di] += beta[a, b]
                pdpg = self.pd * self.gate_probability
                tr.score += math.log(max((1 - pdpg) + float(lik[a].sum()), 1e-300))
                self._update_track(tr, items, beta0=float(beta[a, -1]))
                tr.last_nis, tr.last_nis_dof = float("nan"), 0
                if beta[a, -1] < 0.5:
                    hits.add(ti)
                    best = max(range(len(items)), key=lambda b: items[b][0])
                    self._record(tr, items[best][1], t)
        return hits, det_weight

    # ---- public -----------------------------------------------------------
    def update(self, detections: list[Detection], t: float, ego=None) -> list[Track]:
        """Advance all tracks to time ``t`` (s), ingest detections, and return
        the confirmed tracks.

        ``ego`` (world frame only): the radar's motion at ``t``: an
        :class:`radarbench.egomotion.EgoState`, a Platform, an
        :class:`~radarbench.egomotion.EgoVelocityEstimate`, a radar-frame velocity
        vector, or ``"estimate"``; None = the tracker's ``platform``, else estimate."""
        if self.frame == "radar" and ego is not None:
            raise ValueError("ego motion is only used with Tracker(frame='world')")
        if self.frame == "world":
            self._ego = self._resolve_ego(ego, detections, t)
        dets = [d for d in detections if self._comps(d)]
        det_comps = [self._comps(d) for d in dets]
        dt = 0.0 if self._t is None else t - self._t
        self._t = t
        for tr in self.tracks:
            self._predict(tr, dt)
            tr.age += 1
        self.last_assignment, self.last_beta = {}, {}
        gated = self._gate_all(dets, det_comps)
        pdpg = self.pd * self.gate_probability

        if self.association == "jpda":
            hits, det_weight = self._associate_jpda(gated, dets, t)
            unused = [di for di in range(len(dets)) if det_weight[di] < 0.5]
        else:
            if self.confirmed_first:
                pairs = self._assign_by_priority(gated, len(dets))
            else:
                pairs = (
                    self._assign_gnn(gated, len(self.tracks), len(dets))
                    if self.association == "gnn"
                    else self._assign_nn(gated)
                )
            hits = set()
            for ti, di in pairs:
                tr = self.tracks[ti]
                d2, dof, comps, s = gated[(ti, di)]
                tr.score += math.log(max(self.pd * _gauss(d2, s) / self._clutter_at(dets[di]), 1e-300))
                tr.last_nis, tr.last_nis_dof = d2, dof
                self._update_track(tr, [(1.0, dets[di], comps)])
                self._record(tr, dets[di], t)
                self.last_assignment[tr.id] = di
                hits.add(ti)
            used = {di for _, di in pairs}
            unused = [di for di in range(len(dets)) if di not in used]

        pending = getattr(self, "_pending_removal", set())
        for ti, tr in enumerate(self.tracks):
            if tr.id in pending:  # merged into another track earlier in this update: already deleted
                continue
            hit = ti in hits
            if hit:
                tr.hits += 1
                tr.misses = 0
            else:
                tr.misses += 1
                if self.association != "jpda":
                    tr.score += math.log(1 - pdpg)
            if not tr.confirmed:
                tr.window.append(hit)
                if self._evidence_enough(tr) and self._range_rate_ok(tr) and not self._part_of_confirmed(tr):
                    self._confirm(tr, t)

        # Birth exclusion: a detection just outside the gate of a track that got no
        # detection this frame is far more likely that track's own unlucky detection
        # (1 % of true detections fall outside a 99 % gate) than a new object, so it
        # does not start a duplicate track. Tracks that did get a detection do not
        # exclude anything, so a new object appearing next to them still starts one.
        lonely = [ti for ti in range(len(self.tracks)) if ti not in hits]
        blanked = self._sidelobes(dets) if self.sidelobe_db is not None else set()
        for di in unused:
            if di in blanked or any((ti, di) in self._near for ti in lonely):
                continue
            self.tracks.append(self._new_track(dets[di], t))

        keep = []
        pending = getattr(self, "_pending_removal", set())
        for tr in self.tracks:
            if tr.id in pending:  # already recorded in deleted_tracks by _remove
                keep.append(tr)  # (dropped with the other merged tracks below)
                continue
            dead = tr.misses > self.max_misses if tr.confirmed else self._tentative_dead(tr)
            if dead:
                tr.status = "deleted"
                self.deleted_tracks.append(tr)
            else:
                keep.append(tr)
        self.tracks = keep
        if self.merge_range is not None or self.part_range is not None:
            self._merge_extended()
            gone = getattr(self, "_pending_removal", set())
            if gone:
                self.tracks = [tr for tr in self.tracks if tr.id not in gone]
                self._pending_removal = set()
        for tr in self.tracks:
            if tr.frame == "world":
                tr.ego = self._ego
            tr.history.append((t, tr.state.copy()))
        if self._attitude_unknown and not self._turn_warned:
            self._check_unknown_turn()
        return self.confirmed_tracks

    @property
    def confirmed_tracks(self) -> list[Track]:
        """The confirmed tracks (with ``report_misses`` set: only those that missed at most that many frames in a row)."""
        m = self.report_misses
        return [tr for tr in self.tracks if tr.confirmed and (m is None or tr.misses <= m)]


def nees(track: Track, truth_state) -> float:
    """Normalised estimation error squared e^T P^-1 e for ``[x, y, vx, vy]``.

    If the filter's covariance is honest, NEES is chi-square with 4 degrees of
    freedom (mean 4); much larger means the filter is overconfident.
    """
    e = np.asarray(truth_state, float)[:4] - track.state
    return float(e @ np.linalg.solve(track.cov, e))


# ===========================================================================
# alpha-beta filter (unchanged)
# ===========================================================================


class AlphaBetaFilter:
    """Fixed-gain alpha-beta tracker for one coordinate (e.g. range).

    First principles: predict ``x += v * dt``, then correct with the residual
    ``r = z - x``: ``x += alpha * r`` and ``v += beta * r / dt``. It is a Kalman
    filter whose gains have been frozen at constant values, so it costs almost
    nothing and is easy to reason about. Larger alpha/beta follow manoeuvres
    faster but smooth noise less. If ``z_rate`` (a Doppler measurement) is given,
    the velocity is also blended toward it with weight ``gamma``.

    The Kalata relation ``beta = 2 (2 - alpha) - 4 sqrt(1 - alpha)`` gives the
    steady-state optimum for a constant-velocity target in white noise.
    """

    def __init__(self, alpha: float = 0.5, beta: float | None = None, gamma: float = 0.0):
        self.alpha = alpha
        self.beta = beta if beta is not None else 2 * (2 - alpha) - 4 * math.sqrt(1 - alpha)
        self.gamma = gamma
        self.x: float | None = None
        self.v = 0.0
        self.t: float | None = None

    def update(self, z: float, t: float, z_rate: float | None = None) -> tuple[float, float]:
        if self.x is None:
            self.x, self.t = z, t
            if z_rate is not None:
                self.v = z_rate
            return self.x, self.v
        dt = t - self.t
        self.t = t
        x_pred = self.x + self.v * dt
        r = z - x_pred
        self.x = x_pred + self.alpha * r
        if dt > 0:
            self.v = self.v + self.beta * r / dt
        if z_rate is not None:
            self.v = (1 - self.gamma) * self.v + self.gamma * z_rate
        return self.x, self.v


# ===========================================================================
# tracking metrics
# ===========================================================================


@dataclass
class TruthPoint:
    """A true object at one instant: position (m) and velocity (m/s; NaN if unknown)."""

    label: str
    x: float
    y: float
    vx: float = float("nan")
    vy: float = float("nan")
    vr: float = float("nan")

    @property
    def range(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def radial_velocity(self) -> float:
        if math.isfinite(self.vr):
            return self.vr
        return (self.x * self.vx + self.y * self.vy) / max(self.range, 1e-9)


def truth_point(obj, t: float, index: int = 0) -> TruthPoint:
    """Turn a truth object into a :class:`TruthPoint` at time ``t``.

    * ``TruthPoint``: used as is (a snapshot).
    * ``CartesianTarget``-like (has ``x, y, vx, vy``): a straight-line
      trajectory, evaluated at ``t``.
    * ``Target``-like (has ``range, velocity, angle_deg``): a snapshot already at
      ``t`` (as :func:`radarbench.simulate_scene` yields); only the radial velocity
      is known, so the 2-D velocity is NaN.
    """
    if isinstance(obj, TruthPoint):
        return obj
    label = getattr(obj, "label", "") or f"truth{index}"
    if hasattr(obj, "vx"):
        return TruthPoint(label, obj.x + obj.vx * t, obj.y + obj.vy * t, obj.vx, obj.vy)
    th = math.radians(obj.angle_deg)
    r = obj.range if math.isfinite(obj.range) else float("nan")
    return TruthPoint(label, r * math.sin(th), r * math.cos(th), vr=obj.velocity)


def _cdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1))


def _opt_assign(cost: np.ndarray) -> list[tuple[int, int]]:
    from .bench import assign_min_cost as _assign

    return _assign(cost) if cost.size else []


def ospa(estimates, truths, c: float = 10.0, p: float = 2.0) -> dict:
    """OSPA distance between two point sets (Schuhmacher, Vo & Vo 2008).

    Pair the smaller set optimally with the larger one; each pair costs its
    distance (capped at ``c``) and every unpaired point costs ``c``; average over
    the larger count and take the p-th root. 0 = perfect; ``c`` = nothing right.
    Returns ``{"ospa", "localisation", "cardinality"}`` (the two parts add up to
    ospa^p before the root).
    """
    x = np.asarray(estimates, float).reshape(len(estimates), -1) if len(estimates) else np.zeros((0, 2))
    y = np.asarray(truths, float).reshape(len(truths), -1) if len(truths) else np.zeros((0, 2))
    m, n = sorted((len(x), len(y)))
    if n == 0:
        return {"ospa": 0.0, "localisation": 0.0, "cardinality": 0.0}
    loc = 0.0
    if m:
        d = np.minimum(_cdist(x, y), c) ** p
        loc = sum(d[i, j] for i, j in _opt_assign(d))
    card = c**p * (n - m)
    return {
        "ospa": float(((loc + card) / n) ** (1 / p)),
        "localisation": float((loc / n) ** (1 / p)),
        "cardinality": float((card / n) ** (1 / p)),
    }


def gospa(estimates, truths, c: float = 10.0, p: float = 2.0, alpha: float = 2.0) -> dict:
    """GOSPA distance (Rahmathullah, Garcia-Fernandez & Svensson 2017), alpha = 2.

    Unlike OSPA it is not averaged, so it grows with the number of mistakes,
    and with alpha = 2 it splits into localisation error of the pairs closer
    than ``c``, plus ``c^p / 2`` per missed target and per false track.
    Returns ``{"gospa", "localisation", "missed", "false", "n_missed", "n_false"}``.
    """
    x = np.asarray(estimates, float).reshape(len(estimates), -1) if len(estimates) else np.zeros((0, 2))
    y = np.asarray(truths, float).reshape(len(truths), -1) if len(truths) else np.zeros((0, 2))
    pairs = []
    if len(x) and len(y):
        d = _cdist(x, y)
        cost = np.minimum(d, c) ** p
        # leaving both unpaired costs c^p/alpha each = c^p (alpha = 2): only pairs closer than c help
        pairs = [(i, j) for i, j in _opt_assign(cost) if d[i, j] < c]
        loc = float(sum(d[i, j] ** p for i, j in pairs))
    else:
        loc = 0.0
    n_false, n_missed = len(x) - len(pairs), len(y) - len(pairs)
    half = c**p / alpha
    total = loc + half * (n_false + n_missed)
    return {
        "gospa": float(total ** (1 / p)),
        "localisation": float(loc ** (1 / p)),
        "missed": float((half * n_missed) ** (1 / p)),
        "false": float((half * n_false) ** (1 / p)),
        "n_missed": n_missed,
        "n_false": n_false,
    }


def _rms(v) -> float:
    a = np.asarray([x for x in v if math.isfinite(x)], float)
    return float(np.sqrt(np.mean(a**2))) if a.size else float("nan")


class TrackScorer:
    """Score tracker output against truth, frame by frame.

    Call :meth:`add` once per frame with the reported (confirmed) tracks and the
    true objects present, then :meth:`summary` / :meth:`report`.

    Per frame, tracks and truths are paired one-to-one (Hungarian algorithm) by
    distance: 2-D position for range+angle tracks, range for range-only tracks,
    radial velocity for Doppler-only tracks. A pair counts only if closer than
    ``max_distance`` (m) or ``max_velocity_distance`` (m/s, Doppler tracks).

    Metrics, all from the pairing history:

    * **OSPA / GOSPA** per frame (position, cut-off ``c``), averaged.
    * **ID switches**: a true object is followed by a different track ID than
      the last one that followed it (CLEAR-MOT, Bernardin & Stiefelhagen 2008).
    * **Fragmentations**: a true object's coverage stops and later resumes.
    * **Track purity**: of the frames a track was paired, the share spent on its
      most frequent true object (1 = never jumped between objects).
    * **False tracks**: tracks paired with a true object in under half of the
      frames they were reported; plus the mean number of unpaired tracks per frame.
    * **Time to confirm**: first time an object is followed minus first time it
      was present.
    * **Errors**: per object and per track, RMS position, range, radial-velocity
      and 2-D velocity error (estimate minus truth). Velocity is always checked:
      a track can sit on the right spot while its velocity is wrong.
    """

    def __init__(self, max_distance: float = 5.0, max_velocity_distance: float = 2.0, c: float = 10.0, p: float = 2.0):
        self.max_distance, self.max_velocity_distance = max_distance, max_velocity_distance
        self.c, self.p = c, p
        self.frames: list[dict] = []
        self._last: dict[str, int] = {}

    def add(self, t: float, tracks: Sequence[Track], truth: Sequence) -> dict:
        tps = [truth_point(o, t, i) for i, o in enumerate(truth)]
        tracks = list(tracks)
        cost = np.full((len(tracks), len(tps)), 1e9)
        for a, tr in enumerate(tracks):
            for b, tp in enumerate(tps):
                if tr.kind == "xy":
                    dn = math.hypot(tr.state[0] - tp.x, tr.state[1] - tp.y) / self.max_distance
                elif tr.kind == "range":
                    dn = abs(tr.range - tp.range) / self.max_distance
                else:
                    dn = abs(tr.radial_velocity - tp.radial_velocity) / self.max_velocity_distance
                if math.isfinite(dn) and dn <= 1:
                    cost[a, b] = dn
        # CLEAR-MOT rule: a (truth, track) correspondence from the last frame is kept
        # while it stays within the threshold, so two objects passing close by do not
        # make the score flip between them; the rest are paired optimally.
        pairs = []
        id_of = {tr.id: a for a, tr in enumerate(tracks)}
        lab_of = {tp.label: b for b, tp in enumerate(tps)}
        for lab, tid in self._last.items():
            a, b = id_of.get(tid), lab_of.get(lab)
            if a is not None and b is not None and cost[a, b] < 1e8:
                pairs.append((a, b))
        if cost.size:
            ka, kb = {a for a, _ in pairs}, {b for _, b in pairs}
            ra = [a for a in range(len(tracks)) if a not in ka]
            rb = [b for b in range(len(tps)) if b not in kb]
            if ra and rb:
                sub = cost[np.ix_(ra, rb)]
                pairs += [(ra[i], rb[j]) for i, j in _opt_assign(sub) if sub[i, j] < 1e8]
        self._last = {tps[b].label: tracks[a].id for a, b in pairs}
        xy = [tr.state[:2] for tr in tracks if tr.kind == "xy"]
        tpos = [(tp.x, tp.y) for tp in tps if math.isfinite(tp.x)]
        rec = {
            "t": t,
            "truth": [tp.label for tp in tps],
            "tracks": [tr.id for tr in tracks],
            "pairs": [],
            "ospa": ospa(xy, tpos, self.c, self.p),
            "gospa": gospa(xy, tpos, self.c, self.p),
        }
        for a, b in pairs:
            tr, tp = tracks[a], tps[b]
            pos = math.hypot(tr.state[0] - tp.x, tr.state[1] - tp.y) if tr.kind == "xy" else float("nan")
            v2 = math.hypot(tr.state[2] - tp.vx, tr.state[3] - tp.vy) if tr.kind == "xy" else float("nan")
            rec["pairs"].append(
                {
                    "track": tr.id,
                    "truth": tp.label,
                    "position_error": pos,
                    "range_error": tr.range - tp.range,
                    "radial_velocity_error": tr.radial_velocity - tp.radial_velocity,
                    "velocity_error_2d": v2,
                }
            )
        self.frames.append(rec)
        return rec

    def summary(self) -> dict:
        fr = self.frames
        first_seen, first_track, last_tid, gap = {}, {}, {}, {}
        id_sw, frag = {}, {}
        per_truth: dict[str, list] = {}
        per_track: dict[int, dict] = {}
        unpaired = []
        for rec in fr:
            paired = {p["truth"]: p for p in rec["pairs"]}
            for lab in rec["truth"]:
                first_seen.setdefault(lab, rec["t"])
                id_sw.setdefault(lab, 0)
                frag.setdefault(lab, 0)
                if lab in paired:
                    tid = paired[lab]["track"]
                    first_track.setdefault(lab, rec["t"])
                    if lab in last_tid and last_tid[lab] != tid:
                        id_sw[lab] += 1
                    if gap.get(lab):
                        frag[lab] += 1
                    last_tid[lab], gap[lab] = tid, False
                    per_truth.setdefault(lab, []).append(paired[lab])
                elif lab in last_tid:
                    gap[lab] = True
            by_track = {p["track"]: p for p in rec["pairs"]}
            for tid in rec["tracks"]:
                d = per_track.setdefault(tid, {"frames": 0, "truths": {}, "errs": []})
                d["frames"] += 1
                if tid in by_track:
                    lab = by_track[tid]["truth"]
                    d["truths"][lab] = d["truths"].get(lab, 0) + 1
                    d["errs"].append(by_track[tid])
            unpaired.append(len(rec["tracks"]) - len(rec["pairs"]))

        def errs(lst):
            return {
                "position_rmse": _rms(e["position_error"] for e in lst),
                "range_rmse": _rms(e["range_error"] for e in lst),
                "radial_velocity_rmse": _rms(e["radial_velocity_error"] for e in lst),
                "velocity_rmse_2d": _rms(e["velocity_error_2d"] for e in lst),
            }

        tracks_out, n_false, dom_sum, matched_sum = {}, 0, 0, 0
        for tid, d in per_track.items():
            matched = sum(d["truths"].values())
            dom = max(d["truths"].values()) if d["truths"] else 0
            dom_sum, matched_sum = dom_sum + dom, matched_sum + matched
            false = matched < 0.5 * d["frames"]
            n_false += false
            tracks_out[tid] = {
                "frames": d["frames"],
                "truth": max(d["truths"], key=d["truths"].get) if dom else None,
                "purity": dom / matched if matched else float("nan"),
                "false": false,
                **errs(d["errs"]),
            }
        all_pairs = [p for rec in fr for p in rec["pairs"]]
        duration = (fr[-1]["t"] - fr[0]["t"]) if len(fr) > 1 else float("nan")
        ttc = {lab: (first_track[lab] - first_seen[lab]) if lab in first_track else float("nan") for lab in first_seen}
        n = len(fr)
        return {
            "n_frames": n,
            "ospa": float(np.mean([r["ospa"]["ospa"] for r in fr])) if n else float("nan"),
            "gospa": float(np.mean([r["gospa"]["gospa"] for r in fr])) if n else float("nan"),
            "gospa_missed_per_frame": float(np.mean([r["gospa"]["n_missed"] for r in fr])) if n else float("nan"),
            "gospa_false_per_frame": float(np.mean([r["gospa"]["n_false"] for r in fr])) if n else float("nan"),
            "id_switches": int(sum(id_sw.values())),
            "fragmentations": int(sum(frag.values())),
            "track_purity": dom_sum / matched_sum if matched_sum else float("nan"),
            "n_tracks": len(per_track),
            "n_false_tracks": int(n_false),
            "false_tracks_per_frame": float(np.mean(unpaired)) if n else float("nan"),
            "false_track_rate_per_s": n_false / duration if duration and duration > 0 else float("nan"),
            "time_to_confirm": ttc,
            "mean_time_to_confirm": (
                float(np.mean([v for v in ttc.values() if math.isfinite(v)]))
                if any(math.isfinite(v) for v in ttc.values())
                else float("nan")
            ),
            "coverage": {lab: len(per_truth.get(lab, [])) / sum(lab in r["truth"] for r in fr) for lab in first_seen},
            **errs(all_pairs),
            "per_truth": {
                lab: {"id_switches": id_sw[lab], "fragmentations": frag[lab], **errs(v)}
                for lab, v in ((k, per_truth.get(k, [])) for k in first_seen)
            },
            "per_track": tracks_out,
        }

    def report(self, label: str = "") -> str:
        s = self.summary()
        lines = [label] if label else []
        lines.append(
            f"OSPA {s['ospa']:.2f} m  GOSPA {s['gospa']:.2f} m  ID switches {s['id_switches']}  "
            f"fragmentations {s['fragmentations']}  purity {s['track_purity']:.2f}  "
            f"false tracks {s['n_false_tracks']}"
        )
        lines.append(f"{'truth':<12}{'cover':>6}{'t_conf':>8}{'pos rms':>9}{'vr rms':>8}{'v2d rms':>9}")
        for lab, d in s["per_truth"].items():
            lines.append(
                f"{lab:<12}{s['coverage'][lab]:>6.2f}{s['time_to_confirm'][lab]:>7.2f}s"
                f"{d['position_rmse']:>8.2f}m{d['radial_velocity_rmse']:>6.2f}m/s"
                f"{d['velocity_rmse_2d']:>6.2f}m/s"
            )
        return "\n".join(lines)


def score_tracks(frames, **kwargs) -> dict:
    """Convenience: ``frames`` = iterable of (t, tracks, truth) -> :meth:`TrackScorer.summary`."""
    sc = TrackScorer(**kwargs)
    for t, tracks, truth in frames:
        sc.add(t, tracks, truth)
    return sc.summary()
