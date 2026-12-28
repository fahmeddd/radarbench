"""How objects move between two frames: constant velocity, constant turn, a mix of models (IMM), and the alpha-beta filter.

Use these through :mod:`radarbench.tracking`."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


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
