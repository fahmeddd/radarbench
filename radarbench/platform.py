"""A radar on the move: platform motion, reference frames and scene events.

First principles
----------------
A radar measures everything *relative to itself*. Range is the distance from the
antenna to the object; radial velocity is how fast that distance changes. When
the radar sits still, a parked car has radial velocity zero. Put the radar on a
moving car and the same parked car seems to rush towards it: its distance
shrinks at the rate the radar approaches it. For a target at world position
``p_t`` with world velocity ``v_t``, seen from an antenna at ``p_a`` moving at
``v_a``::

    u   = (p_t - p_a) / |p_t - p_a|      unit vector, radar -> target (line of sight)
    R   = |p_t - p_a|                    range
    v_r = (v_t - v_a) . u                radial velocity relative to the radar

So a stationary object (``v_t = 0``) has ``v_r = -v_a . u``: minus the radar's own
velocity projected on the line of sight. Straight ahead it approaches at the full
speed; off to the side more slowly (``cos`` of the angle); exactly abeam not at
all. Adding ``v_a . u`` back gives the object's *ground* radial velocity
``v_t . u``, which is zero for anything parked. RadarBench always scores both.

Three reference frames (right-handed, metres)
---------------------------------------------
* **world** ``ENU``: x = East, y = North, z = Up. Targets, blockers and the
  platform path live here.
* **body** (the vehicle): x = right, y = forward, z = up.
* **antenna**: x = right, y = boresight (where the radar looks), z = up: the
  frame :mod:`radarbench.simulate` uses (azimuth = ``atan2(x, y)``, positive to
  the right; elevation = ``atan2(z, hypot(x, y))``, positive up).

Attitude (how the body is turned) is three angles applied in the order
**yaw, then pitch, then roll** (intrinsic z, x', y'')::

    R_world_from_body = Rz(yaw) @ Rx(pitch) @ Ry(roll)

* yaw: turn counter-clockwise (seen from above) about world up; yaw 0 means
  forward = North (+y); a car heading East has yaw = -90 deg.
* pitch: about the body's right axis; positive = nose **up**.
* roll: about the body's forward axis; positive = right side **down**.

The antenna is bolted to the body with a *mounting rotation* (same three angles,
same order; default: looking straight forward) and a *lever arm* (where the
antenna sits in body coordinates, e.g. 20 m up a ship's mast). A rotating body
swings a lever-armed antenna around: its velocity is ``v + omega x (R r)``
(``omega`` = angular velocity), which is why a rolling ship's masthead radar sees
the whole world wobble in Doppler.

Time inside a dwell
-------------------
The simulator (:func:`radarbench.simulate_frame`) asks a target for its range and
direction at **every sample** of the dwell (``trajectory``). A
:class:`RelativeTarget` answers by evaluating the platform and the target at
those exact instants, so turning, rolling and accelerating during the dwell are
all in the echo, and the truth reported at mid-dwell is what an unbiased
Doppler estimate should match (the Round-4 timing model).

Everything here is NumPy-only and vectorised: pass a scalar time or an array of
times of any shape; vectors come back with a trailing axis of 3.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .simulate import CartesianTarget, Target

__all__ = [
    "rot_x",
    "rot_y",
    "rot_z",
    "attitude_matrix",
    "attitude_from_matrix",
    "yaw_pitch_from_velocity",
    "direction_from_az_el",
    "az_el_from_direction",
    "PlatformState",
    "Platform",
    "WorldTarget",
    "as_world_target",
    "RelativeGeometry",
    "relative_geometry",
    "pulse_geometry",
    "RelativeTruth",
    "RelativeTarget",
    "relative_targets",
    "stationary_radial_velocity",
    "ground_radial_velocity",
    "Box",
    "Sphere",
    "Cylinder",
    "line_of_sight",
    "Schedule",
    "TimeVarying",
    "ground_velocity_error",
    "ground_velocity_summary",
    "MovingRadarScenario",
]


# ---------------------------------------------------------------------------
# rotations (vectorised: angles of any shape S -> matrices S + (3, 3))
# ---------------------------------------------------------------------------


def _mat(rows) -> np.ndarray:
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)


def rot_x(a) -> np.ndarray:
    """Rotation by ``a`` rad about +x (right-hand rule): +y turns towards +z."""
    a = np.asarray(a, float)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return _mat([[o, z, z], [z, c, -s], [z, s, c]])


def rot_y(a) -> np.ndarray:
    """Rotation by ``a`` rad about +y: +z turns towards +x."""
    a = np.asarray(a, float)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return _mat([[c, z, s], [z, o, z], [-s, z, c]])


def rot_z(a) -> np.ndarray:
    """Rotation by ``a`` rad about +z: +x turns towards +y (counter-clockwise from above)."""
    a = np.asarray(a, float)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return _mat([[c, -s, z], [s, c, z], [z, z, o]])


def attitude_matrix(yaw, pitch, roll) -> np.ndarray:
    """``R_world_from_body = Rz(yaw) Rx(pitch) Ry(roll)`` (radians; yaw, then pitch, then roll).

    Multiplying a body-frame vector by this matrix expresses it in the world.
    (Written out element by element: the same product, several times faster.)
    """
    y, p, r = np.broadcast_arrays(*(np.asarray(a, float) for a in (yaw, pitch, roll)))
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    R = np.empty(y.shape + (3, 3))
    R[..., 0, 0] = cy * cr - sy * sp * sr
    R[..., 0, 1] = -sy * cp
    R[..., 0, 2] = cy * sr + sy * sp * cr
    R[..., 1, 0] = sy * cr + cy * sp * sr
    R[..., 1, 1] = cy * cp
    R[..., 1, 2] = sy * sr - cy * sp * cr
    R[..., 2, 0] = -cp * sr
    R[..., 2, 1] = sp
    R[..., 2, 2] = cp * cr
    return R


def attitude_from_matrix(R) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of :func:`attitude_matrix`: ``(yaw, pitch, roll)`` in radians.

    From the product: the third row is ``(-cos p sin r, sin p, cos p cos r)`` and
    the second column (body forward in the world) is ``(-sin y cos p, cos y cos p, sin p)``.
    """
    R = np.asarray(R, float)
    pitch = np.arcsin(np.clip(R[..., 2, 1], -1, 1))
    roll = np.arctan2(-R[..., 2, 0], R[..., 2, 2])
    yaw = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    return yaw, pitch, roll


def yaw_pitch_from_velocity(v) -> tuple[np.ndarray, np.ndarray]:
    """Yaw and pitch (rad) that point the body's forward axis along velocity ``v`` (..., 3)."""
    v = np.asarray(v, float)
    return np.arctan2(-v[..., 0], v[..., 1]), np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1]))


def direction_from_az_el(az_deg, el_deg) -> np.ndarray:
    """Unit vector (antenna frame) for azimuth/elevation in degrees: ``(sin a cos e, cos a cos e, sin e)``."""
    a, e = np.radians(np.asarray(az_deg, float)), np.radians(np.asarray(el_deg, float))
    return np.stack(np.broadcast_arrays(np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)), axis=-1)


def az_el_from_direction(d) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth and elevation in degrees of direction(s) ``d`` (..., 3) in the antenna frame."""
    d = np.asarray(d, float)
    return (
        np.degrees(np.arctan2(d[..., 0], d[..., 1])),
        np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1]))),
    )


def _vec(x) -> np.ndarray:
    v = np.asarray(x, float).ravel()
    if v.size == 1:
        v = np.repeat(v, 3)
    if v.size == 2:
        v = np.r_[v, 0.0]
    if v.size != 3:
        raise ValueError("expected a 2- or 3-vector")
    return v


def _mv(R, v) -> np.ndarray:
    """Matrix(es) ``R`` (..., 3, 3) times vector(s) ``v`` (..., 3), broadcasting."""
    return np.einsum("...ij,...j->...i", R, v)


def _swap(R) -> np.ndarray:
    return np.swapaxes(R, -1, -2)


# ---------------------------------------------------------------------------
# motion models: each returns (p, v, a, yaw, pitch, roll) at times t (shape S)
# ---------------------------------------------------------------------------


class _Constant:
    def __init__(self, p0, v, a, att):
        self.p0, self.v, self.a, self.att = _vec(p0), _vec(v), _vec(a), att

    def __call__(self, t):
        tt = t[..., None]
        p = self.p0 + self.v * tt + 0.5 * self.a * tt * tt
        v = self.v + self.a * tt
        a = np.broadcast_to(self.a, t.shape + (3,)).copy()
        if self.att is None:  # point along the velocity
            yaw, pitch = yaw_pitch_from_velocity(v)
            if not np.any(self.v) and not np.any(self.a):
                yaw, pitch = np.zeros(t.shape), np.zeros(t.shape)
            roll = np.zeros(t.shape)
        else:
            yaw, pitch, roll = (np.full(t.shape, x) for x in self.att)
        return p, v, a, yaw, pitch, roll


class _PlanarPath:
    """Constant speed, piecewise-constant yaw rate (straight lines and circular arcs).

    On a segment starting at time t_k, heading psi_k, position p_k, with yaw rate w:
    psi = psi_k + w tau, forward f(psi) = (-sin psi, cos psi), and integrating
    ``speed * f`` gives ``p = p_k + speed/w (cos psi - cos psi_k, sin psi - sin psi_k)``
    (``p_k + speed tau f(psi_k)`` when w = 0). Acceleration = ``speed w (-cos psi, -sin psi)``,
    the centripetal ``speed^2 / radius`` pointing to the turn's centre.
    """

    def __init__(self, start, yaw0: float, speed: float, segments, height: float):
        self.speed, self.height = float(speed), float(height)
        dur = np.array([float(d) for d, _ in segments] or [np.inf])
        w = np.array([float(r) for _, r in segments] or [0.0])
        if np.any(dur[:-1] <= 0) or not np.all(np.isfinite(dur[:-1])):
            raise ValueError("segment durations must be positive and finite (the last may be inf)")
        n = len(dur)
        self.t0 = np.zeros(n)
        self.psi0 = np.zeros(n)
        self.p0 = np.zeros((n, 2))
        self.w = w
        self.p0[0], self.psi0[0] = np.asarray(start, float)[:2], yaw0
        for k in range(1, n):
            self.t0[k] = self.t0[k - 1] + dur[k - 1]
            p, _, _, psi = self._seg(k - 1, np.array(dur[k - 1]))
            self.p0[k], self.psi0[k] = p, psi

    def _seg(self, k, tau):
        w, psi0, v = self.w[k], self.psi0[k], self.speed
        psi = psi0 + w * tau
        f = np.stack([-np.sin(psi), np.cos(psi)], axis=-1)
        ws = np.where(w == 0, 1.0, w)
        arc = np.stack([np.cos(psi) - np.cos(psi0), np.sin(psi) - np.sin(psi0)], axis=-1) * (v / ws)[..., None]
        line = v * np.asarray(tau)[..., None] * np.stack([-np.sin(psi0), np.cos(psi0)], axis=-1)
        p = self.p0[k] + np.where(np.asarray(w)[..., None] == 0, line, arc)
        a = (v * w)[..., None] * np.stack([-np.cos(psi), -np.sin(psi)], axis=-1)
        return p, v * f, a, psi

    def __call__(self, t):
        k = np.clip(np.searchsorted(self.t0, t, side="right") - 1, 0, len(self.t0) - 1)
        p2, v2, a2, psi = self._seg(k, t - self.t0[k])
        z = np.zeros(t.shape)
        p = np.concatenate([p2, np.full(t.shape + (1,), self.height)], axis=-1)
        v = np.concatenate([v2, z[..., None]], axis=-1)
        a = np.concatenate([a2, z[..., None]], axis=-1)
        return p, v, a, psi, z, z.copy()


class _Ship:
    """Straight course at constant speed plus sinusoidal roll, pitch and heave."""

    def __init__(self, p0, speed, yaw, roll, pitch, heave):
        self.p0, self.speed, self.yaw = _vec(p0), float(speed), float(yaw)
        self.roll, self.pitch, self.heave = roll, pitch, heave  # (amplitude, omega, phase)

    @staticmethod
    def _sine(spec, t):
        amp, om, ph = spec
        x = om * t + ph
        return amp * np.sin(x), amp * om * np.cos(x), -amp * om * om * np.sin(x)

    def __call__(self, t):
        f = np.array([-math.sin(self.yaw), math.cos(self.yaw), 0.0])
        h, hd, hdd = self._sine(self.heave, t)
        up = np.array([0.0, 0.0, 1.0])
        p = self.p0 + self.speed * t[..., None] * f + h[..., None] * up
        v = self.speed * f + hd[..., None] * up
        a = hdd[..., None] * up
        return (p, v, a, np.full(t.shape, self.yaw), self._sine(self.pitch, t)[0], self._sine(self.roll, t)[0])


class _Hermite:
    """Cubic Hermite interpolation through samples (C1: position and velocity continuous).

    Between samples i and i+1 (step h, s = (t - t_i)/h in [0, 1]) the curve is
    ``y = h00 y_i + h10 h m_i + h01 y_{i+1} + h11 h m_{i+1}`` with the textbook
    basis polynomials h00 = 2s^3-3s^2+1, h10 = s^3-2s^2+s, h01 = -2s^3+3s^2, h11 = s^3-s^2;
    slopes ``m`` are given (measured velocities) or central differences. Outside
    the samples the end segment's cubic is extended.
    """

    def __init__(self, times, values, slopes=None):
        self.t = np.asarray(times, float).ravel()
        self.y = np.asarray(values, float).reshape(len(self.t), -1)
        if len(self.t) < 2 or np.any(np.diff(self.t) <= 0):
            raise ValueError("need at least two samples with increasing times")
        self.m = (
            np.gradient(self.y, self.t, axis=0) if slopes is None else np.asarray(slopes, float).reshape(self.y.shape)
        )

    def __call__(self, t):
        i = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)
        h = (self.t[i + 1] - self.t[i])[..., None]
        s = ((t - self.t[i])[..., None]) / h
        y0, y1, m0, m1 = self.y[i], self.y[i + 1], self.m[i], self.m[i + 1]
        s2, s3 = s * s, s * s * s
        val = (2 * s3 - 3 * s2 + 1) * y0 + (s3 - 2 * s2 + s) * h * m0 + (-2 * s3 + 3 * s2) * y1 + (s3 - s2) * h * m1
        d1 = (
            (6 * s2 - 6 * s) * y0 + (3 * s2 - 4 * s + 1) * h * m0 + (-6 * s2 + 6 * s) * y1 + (3 * s2 - 2 * s) * h * m1
        ) / h
        d2 = ((12 * s - 6) * y0 + (6 * s - 4) * h * m0 + (-12 * s + 6) * y1 + (6 * s - 2) * h * m1) / (h * h)
        return val, d1, d2


def _smooth(t, y, half: float, slopes=None) -> tuple[np.ndarray, np.ndarray]:
    """Value and slope at every sample time of the parabola that fits the samples within ``half`` seconds best (least
    squares).

    With measured ``slopes`` (velocities) each one adds an equation ``b + c tau = m_i``, multiplied by ``half`` so
    that both kinds are lengths. A window with fewer than 4 samples is widened to the 4 nearest."""
    n, out, d = len(t), np.empty_like(y), np.empty_like(y)
    lo, hi = np.searchsorted(t, t - half - 1e-12), np.searchsorted(t, t + half + 1e-12)
    for i in range(n):
        a, b = lo[i], hi[i]
        while b - a < min(4, n):
            if a > 0 and (b == n or t[i] - t[a - 1] <= t[b] - t[i]):
                a -= 1
            else:
                b += 1
        x = (t[a:b] - t[i]) / half
        m, rhs = np.column_stack([np.ones_like(x), x, x * x]), y[a:b]
        if slopes is not None:
            m = np.vstack([m, np.column_stack([np.zeros_like(x), np.ones_like(x), 2 * x])])
            rhs = np.vstack([rhs, slopes[a:b] * half])
        c = np.linalg.lstsq(m, rhs, rcond=None)[0]
        out[i], d[i] = c[0], c[1] / half
    return out, d


def _speed_noise(t, p) -> float:
    """Speed error (m/s, one axis) that jitter in the positions causes when speeds are taken from neighbouring
    samples; 0 if this cannot be told.

    Four neighbouring samples and their real time stamps give a third divided difference, ``sum_j w_j p_j`` with
    ``w_j = 1 / prod_k (t_j - t_k)``. For independent errors of standard deviation sigma its own is ``sigma sqrt(sum
    w_j^2)``, while a path followed at a high rate contributes almost nothing. Between samples the error is up to
    about three times what is returned. Logs slower than 8 Hz are not judged: there, real changes of motion look the
    same as jitter."""
    if len(t) < 8:
        return 0.0
    step = float(np.median(np.diff(t)))
    if step > 0.125:
        return 0.0
    at = np.stack([t[j : len(t) - 3 + j] for j in range(4)], axis=1)
    ok = np.max(np.diff(at, axis=1), axis=1) < 2 * step  # not across gaps
    if ok.sum() < 5:
        return 0.0
    gap = at[:, :, None] - at[:, None, :] + np.eye(4)
    w = 1 / np.prod(gap, axis=2)
    d = sum(w[:, j, None] * p[j : len(t) - 3 + j] for j in range(4)) / np.linalg.norm(w, axis=1)[:, None]
    return float(np.max(np.sqrt(np.mean(d[ok] ** 2, axis=0)))) / (math.sqrt(2) * step)


class _Sampled:
    def __init__(self, times, positions, velocities, attitudes, smooth_s=None):
        p = np.asarray(positions, float)
        if p.ndim != 2 or p.shape[1] not in (2, 3):
            raise ValueError("positions must be (N, 3) (or (N, 2) on the ground)")
        if p.shape[1] == 2:
            p = np.column_stack([p, np.zeros(len(p))])
        t = np.asarray(times, float).ravel()
        v = None if velocities is None else np.asarray(velocities, float).reshape(len(p), -1)
        if v is not None and v.shape[1] == 2:
            v = np.column_stack([v, np.zeros(len(v))])
        a = (
            None
            if attitudes is None
            else np.unwrap(np.radians(np.asarray(attitudes, float).reshape(len(p), 3)), axis=0)
        )
        da = None
        if smooth_s is not None:
            _Hermite(t, p)  # checks the times
            if not smooth_s > 0 or not np.all(np.isfinite(p)):
                raise ValueError("smooth_s must be a positive number of seconds, and the positions finite")
            if smooth_s < 3 * float(np.median(np.diff(t))):
                step = float(np.median(np.diff(t)))
                raise ValueError(
                    f"smooth_s = {smooth_s:g} s holds fewer than 4 samples of this log (one every {step:.3g} s): a parabola "
                    "through them would round off real motion. Use a longer window, or none for a slow, clean log"
                )
            p, v = _smooth(t, p, 0.5 * smooth_s, v)
            if a is not None:
                a, da = _smooth(t, a, 0.5 * smooth_s)
        else:
            noise = _speed_noise(t, p) if len(t) == len(p) else 0.0
            if noise > 0.1:
                warnings.warn(
                    f"the positions jitter: speeds taken from neighbouring samples are off by about {noise:.2g} m/s. "
                    f"Pass smooth_s (for a car, 0.3 to 0.5 s) to fit a smooth path through them",
                    stacklevel=3,
                )
        self.pos = _Hermite(t, p, v)
        self.att = None if a is None else _Hermite(t, a, da)

    def __call__(self, t):
        p, v, a = self.pos(t)
        if self.att is None:
            yaw, pitch = yaw_pitch_from_velocity(v)
            roll = np.zeros(t.shape)
        else:
            ang = self.att(t)[0]
            yaw, pitch, roll = ang[..., 0], ang[..., 1], ang[..., 2]
        return p, v, a, yaw, pitch, roll


# ---------------------------------------------------------------------------
# the platform
# ---------------------------------------------------------------------------


@dataclass
class PlatformState:
    """Everything about the platform at times ``t`` (arrays; vectors have a trailing axis of 3).

    ``position``, ``velocity``, ``acceleration``: the body's reference point in
    the world (ENU). ``yaw``, ``pitch``, ``roll``: radians. ``rotation``: body ->
    world matrix. ``antenna_position``, ``antenna_velocity``: the antenna phase
    centre (lever arm and rotation included). ``antenna_rotation``: antenna ->
    world matrix (its columns are the antenna's right, boresight and up axes in
    the world). ``angular_velocity``: world frame, rad/s.
    """

    t: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: np.ndarray
    pitch: np.ndarray
    roll: np.ndarray
    rotation: np.ndarray
    angular_velocity: np.ndarray
    antenna_position: np.ndarray
    antenna_velocity: np.ndarray
    antenna_rotation: np.ndarray


class Platform:
    """Where the radar is, how fast it moves and which way it points, at any time.

    Build one with a constructor (:meth:`stationary`, :meth:`constant_velocity`,
    :meth:`waypoints`, :meth:`turning_car`, :meth:`ship`, :meth:`from_samples`,
    :meth:`from_track`). ``mount_*_deg`` turn the antenna relative to the body
    (yaw +90 = looking left, pitch -5 = tilted down 5 deg), and ``lever_arm`` is
    the antenna's position in body coordinates (x right, y forward, z up), m.
    Conventions: see the module docstring (ENU world; body x right, y forward,
    z up; yaw then pitch then roll).
    """

    _H = 1e-4  # s, step for the attitude derivative (angular velocity)

    def __init__(
        self,
        motion,
        mount_yaw_deg: float = 0.0,
        mount_pitch_deg: float = 0.0,
        mount_roll_deg: float = 0.0,
        lever_arm=(0.0, 0.0, 0.0),
        label: str = "",
    ):
        self._motion = motion
        self.mount_deg = (float(mount_yaw_deg), float(mount_pitch_deg), float(mount_roll_deg))
        self.mount = attitude_matrix(*np.radians(self.mount_deg))  # body <- antenna
        self.lever_arm = _vec(lever_arm)
        self.label = label

    def mounted(
        self, yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0, lever_arm=(0.0, 0.0, 0.0)
    ) -> "Platform":
        """The same motion with a different antenna mounting (a copy)."""
        return Platform(self._motion, yaw_deg, pitch_deg, roll_deg, lever_arm, self.label)

    # ---- constructors ------------------------------------------------------
    @classmethod
    def stationary(
        cls, position=(0.0, 0.0, 0.0), yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0, **mount
    ) -> "Platform":
        """A radar standing still (on a tripod, a pole, a parked car)."""
        att = tuple(math.radians(x) for x in (yaw_deg, pitch_deg, roll_deg))
        return cls(_Constant(position, 0, 0, att), label="stationary", **mount)

    @classmethod
    def constant_velocity(
        cls,
        position,
        velocity,
        acceleration=(0.0, 0.0, 0.0),
        yaw_deg: float | None = None,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        **mount,
    ) -> "Platform":
        """Straight-line motion ``p0 + v t + a t^2 / 2``. ``yaw_deg=None`` points the body along
        the velocity (pitch from the climb angle); otherwise the given attitude is held."""
        att = None if yaw_deg is None else tuple(math.radians(x) for x in (yaw_deg, pitch_deg, roll_deg))
        return cls(_Constant(position, velocity, acceleration, att), label="constant velocity", **mount)

    @classmethod
    def path(cls, start, yaw_deg: float, speed: float, segments, height: float = 0.0, **mount) -> "Platform":
        """Constant speed through ``segments = [(duration_s, yaw_rate_deg_s), ...]``: rate 0 is a
        straight line, anything else an arc of radius ``speed / rate``. After the last segment
        the platform keeps going (give the last duration as ``inf`` to say so explicitly)."""
        segs = [(d, math.radians(r)) for d, r in segments]
        return cls(_PlanarPath(start, math.radians(yaw_deg), speed, segs, height), label="path", **mount)

    @classmethod
    def turning_car(
        cls,
        speed: float = 10.0,
        turn_rate_deg_s: float = 15.0,
        start=(0.0, 0.0),
        yaw_deg: float = 0.0,
        straight_before: float = 0.0,
        turn_duration: float = np.inf,
        height: float = 0.5,
        **mount,
    ) -> "Platform":
        """A car that drives straight for ``straight_before`` s, then turns at a steady
        ``turn_rate_deg_s`` (positive = left) for ``turn_duration`` s, then drives straight on.
        The turn radius is ``speed / turn rate`` (10 m/s at 15 deg/s: 38.2 m)."""
        segs = []
        if straight_before > 0:
            segs.append((straight_before, 0.0))
        segs.append((turn_duration, turn_rate_deg_s))
        if math.isfinite(turn_duration):
            segs.append((np.inf, 0.0))
        p = cls.path(start, yaw_deg, speed, segs, height, **mount)
        p.label = "turning car"
        return p

    @classmethod
    def waypoints(
        cls, points, speed: float, turn_radius: float = 10.0, height: float | None = None, **mount
    ) -> "Platform":
        """Drive through ``points`` ((N, 2) or (N, 3) with one constant height) at ``speed``,
        rounding each corner with a circular arc of ``turn_radius`` (smaller if the legs are
        too short). The arc leaves and joins the straight legs tangentially, so heading and
        velocity never jump; centripetal acceleration is ``speed^2 / radius`` inside turns.
        The path follows the legs closely but cuts each corner by the arc."""
        pts = np.asarray(points, float)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] not in (2, 3):
            raise ValueError("points must be (N, 2) or (N, 3) with N >= 2")
        if height is None:
            height = float(pts[0, 2]) if pts.shape[1] == 3 else 0.0
            if pts.shape[1] == 3 and np.ptp(pts[:, 2]) > 1e-9:
                raise ValueError("waypoints keep one height; pass (N, 2) points and height=")
        d = np.diff(pts[:, :2], axis=0)
        legs = np.hypot(d[:, 0], d[:, 1])
        if np.any(legs <= 0):
            raise ValueError("consecutive waypoints must differ")
        psi = np.arctan2(-d[:, 0], d[:, 1])
        turn = (np.diff(psi) + np.pi) % (2 * np.pi) - np.pi
        radius = np.full(turn.shape, float(turn_radius))
        tang = np.zeros(len(legs) + 1)  # tangent distance cut from each end of each leg, per corner
        for k, dk in enumerate(turn):
            if abs(dk) < 1e-12:
                continue
            tmax = 0.5 * min(legs[k], legs[k + 1])
            t_needed = radius[k] * math.tan(abs(dk) / 2)
            if t_needed > tmax:
                radius[k] = tmax / math.tan(abs(dk) / 2)
                t_needed = tmax
            tang[k + 1] = t_needed
        segs = []
        for k, L in enumerate(legs):
            straight = L - tang[k] - tang[k + 1]
            if straight > 1e-9:
                segs.append((straight / speed, 0.0))
            if k < len(turn) and abs(turn[k]) >= 1e-12:
                segs.append((radius[k] * abs(turn[k]) / speed, math.degrees(math.copysign(speed / radius[k], turn[k]))))
        segs.append((np.inf, 0.0))
        p = cls.path(pts[0, :2], math.degrees(psi[0]), speed, segs, height, **mount)
        p.label = "waypoints"
        return p

    @classmethod
    def ship(
        cls,
        position=(0.0, 0.0, 0.0),
        speed: float = 5.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 5.0,
        roll_period: float = 8.0,
        pitch_deg: float = 2.0,
        pitch_period: float = 6.0,
        heave_m: float = 0.5,
        heave_period: float = 7.0,
        phases_deg=(0.0, 0.0, 0.0),
        **mount,
    ) -> "Platform":
        """A ship on a straight course rocked by waves: roll, pitch and heave are sinusoids
        ``A sin(2 pi t / T + phase)`` (``phases_deg`` = roll, pitch, heave). Put the radar up
        the mast with ``lever_arm=(0, 0, 20)``: the roll then swings it sideways at up to
        ``20 m x roll amplitude (rad) x 2 pi / T``."""
        sp = lambda a, T, ph: (a, 2 * math.pi / T if T else 0.0, math.radians(ph))  # noqa: E731
        ph = phases_deg
        motion = _Ship(
            position,
            speed,
            math.radians(yaw_deg),
            sp(math.radians(roll_deg), roll_period, ph[0]),
            sp(math.radians(pitch_deg), pitch_period, ph[1]),
            sp(heave_m, heave_period, ph[2]),
        )
        return cls(motion, label="ship", **mount)

    @classmethod
    def from_samples(
        cls, times, positions, attitudes_deg=None, velocities=None, smooth_s: float | None = None, **mount
    ) -> "Platform":
        """A measured track (GPS/IMU log): positions (N, 3) at ``times``, optional attitudes
        (N, 3) as yaw, pitch, roll in degrees, optional measured velocities. Smooth cubic
        (Hermite) interpolation between samples; without attitudes the body points along
        the velocity.

        Real logs jitter, and speed is a difference of positions: 1 cm of rounding between samples 10 ms apart is 1
        m/s. ``smooth_s`` (seconds) fits a parabola through the samples (and measured velocities) within a window
        that long around each sample first. Longer windows average more jitter away but round off quick changes; at
        the two ends of the log the window is one-sided and speeds are several times less accurate. It needs at least
        4 samples in a window, so it is for fast logs, not for a GPS fix every second. Without it, a warning says
        when jitter matters (logs of 8 Hz or more). If the log has a speed of its own, pass it as ``velocities``: a
        wheel sensor's speed is usually better than any difference of positions."""
        return cls(_Sampled(times, positions, velocities, attitudes_deg, smooth_s), label="sampled", **mount)

    @classmethod
    def from_track(cls, track, **mount) -> "Platform":
        """A platform following a :class:`radarbench.sar.Track` (SAR frame = world: x, y, z)."""
        if len(track) < 2:
            return cls.stationary(track.positions[0], **mount)
        return cls.from_samples(track.times, track.positions, **mount)

    # ---- evaluation ----------------------------------------------------------
    def _eval(self, t):
        t = np.asarray(t, float)
        return t, self._motion(t)

    def rotation(self, t) -> np.ndarray:
        """Body -> world rotation matrices, shape ``t.shape + (3, 3)``."""
        _, (_, _, _, y, p, r) = self._eval(t)
        return attitude_matrix(y, p, r)

    def angular_velocity(self, t, _R=None) -> np.ndarray:
        """World-frame angular velocity (rad/s) from ``dR/dt R^T`` (a skew matrix), central difference."""
        t = np.asarray(t, float)
        h = self._H
        R = self.rotation(t) if _R is None else _R
        S = (self.rotation(t + h) - self.rotation(t - h)) / (2 * h) @ _swap(R)
        return np.stack([S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]], axis=-1)

    def state(self, t) -> PlatformState:
        """Full state at ``t`` (scalar or any array shape). The last result is cached, so
        several targets rendered on the same sample times share one evaluation."""
        t = np.asarray(t, float)
        if t.size < 64:  # single instants are cheap; only cache whole sample grids
            return self._state(t)
        key = (t.shape, hash(t.tobytes()))
        cache = getattr(self, "_state_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        st = self._state(t)
        self._state_cache = (key, st)
        return st

    def _state(self, t) -> PlatformState:
        t, (p, v, a, yaw, pitch, roll) = self._eval(t)
        R = attitude_matrix(yaw, pitch, roll)
        w = self.angular_velocity(t, R)
        arm = _mv(R, self.lever_arm)
        return PlatformState(t, p, v, a, yaw, pitch, roll, R, w, p + arm, v + np.cross(w, arm), R @ self.mount)

    def position(self, t) -> np.ndarray:
        return self._eval(t)[1][0]

    def velocity(self, t) -> np.ndarray:
        return self._eval(t)[1][1]

    def acceleration(self, t) -> np.ndarray:
        return self._eval(t)[1][2]

    def attitude(self, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(yaw, pitch, roll)`` in radians."""
        return self._eval(t)[1][3:]

    def antenna_position(self, t) -> np.ndarray:
        return self.state(t).antenna_position

    def antenna_velocity(self, t) -> np.ndarray:
        return self.state(t).antenna_velocity

    def antenna_rotation(self, t) -> np.ndarray:
        """Antenna -> world rotation matrices."""
        return self.rotation(t) @ self.mount

    def body_to_world(self, vec, t) -> np.ndarray:
        """Rotate body-frame vector(s) into the world (directions: no translation)."""
        return _mv(self.rotation(t), np.asarray(vec, float))

    def world_to_body(self, vec, t) -> np.ndarray:
        return _mv(_swap(self.rotation(t)), np.asarray(vec, float))

    def antenna_to_world(self, vec, t) -> np.ndarray:
        return _mv(self.antenna_rotation(t), np.asarray(vec, float))

    def world_to_antenna(self, vec, t) -> np.ndarray:
        return _mv(_swap(self.antenna_rotation(t)), np.asarray(vec, float))

    def point_world_to_antenna(self, points, t) -> np.ndarray:
        """World *points* (..., 3) -> antenna-frame coordinates relative to the phase centre."""
        s = self.state(t)
        return _mv(_swap(s.antenna_rotation), np.asarray(points, float) - s.antenna_position)

    def point_antenna_to_world(self, points, t) -> np.ndarray:
        s = self.state(t)
        return s.antenna_position + _mv(s.antenna_rotation, np.asarray(points, float))

    def level_rotation(self, t) -> np.ndarray:
        """World <- *level* frame: yaw-only frame whose y axis is the antenna boresight's
        compass direction and whose z is world up (what a two-ray multipath model needs)."""
        b = self.antenna_rotation(t)[..., :, 1]
        return rot_z(np.arctan2(-b[..., 0], b[..., 1]))

    def level_to_antenna(self, vec, t) -> np.ndarray:
        """Directions in the level frame (see :meth:`level_rotation`) -> antenna frame.
        Identity for a level, untilted antenna; otherwise it adds the pitch/roll/tilt."""
        return self.world_to_antenna(_mv(self.level_rotation(t), np.asarray(vec, float)), t)

    def antenna_height(self, t, ground: float = 0.0) -> np.ndarray:
        """Height of the antenna phase centre above a flat ground/sea at ``z = ground``."""
        return self.antenna_position(t)[..., 2] - ground

    def to_track(self, times, label: str = "platform"):
        """A :class:`radarbench.sar.Track` of antenna phase-centre positions at ``times``
        (one per pulse): the SAR frame is the world frame."""
        from .sar.geometry import Track

        t = np.asarray(times, float).ravel()
        return Track(self.antenna_position(t), t, label)


# ---------------------------------------------------------------------------
# world targets and radar-relative geometry
# ---------------------------------------------------------------------------


@dataclass
class WorldTarget:
    """A point object in world (ENU) coordinates.

    Moves as ``position + velocity t + acceleration t^2 / 2`` or, if ``path`` is a
    :class:`Platform`, follows that path (another car on waypoints, a ship).
    ``appear``/``disappear`` (s): it only exists in between (a car pulling out, a
    pedestrian stepping out from behind a van).
    """

    position: Sequence[float] = (0.0, 0.0, 0.0)
    velocity: Sequence[float] = (0.0, 0.0, 0.0)
    acceleration: Sequence[float] = (0.0, 0.0, 0.0)
    rcs: float = 1.0
    snr_db: float | None = None
    label: str = ""
    appear: float = -np.inf
    disappear: float = np.inf
    path: Platform | None = None

    def state(self, t) -> tuple[np.ndarray, np.ndarray]:
        """World position and velocity at ``t`` (shape ``t.shape + (3,)``)."""
        t = np.asarray(t, float)
        if self.path is not None:
            s = self.path.state(t)
            return s.antenna_position, s.antenna_velocity
        p0, v, a = _vec(self.position), _vec(self.velocity), _vec(self.acceleration)
        tt = t[..., None]
        return p0 + v * tt + 0.5 * a * tt * tt, v + a * tt

    def present(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        return (t >= self.appear) & (t < self.disappear)


def as_world_target(obj) -> WorldTarget:
    """WorldTarget from a WorldTarget, a :class:`~radarbench.simulate.CartesianTarget`
    (its x, y, z read as East, North, Up) or a moving :class:`Platform`."""
    if isinstance(obj, WorldTarget):
        return obj
    if isinstance(obj, CartesianTarget):
        return WorldTarget(
            (obj.x, obj.y, obj.z), (obj.vx, obj.vy, obj.vz), (obj.ax, obj.ay, obj.az), obj.rcs, obj.snr_db, obj.label
        )
    if isinstance(obj, Platform):
        return WorldTarget(path=obj, label=obj.label)
    raise TypeError(f"cannot use {type(obj).__name__} as a world target")


@dataclass
class RelativeGeometry:
    """A target as the radar sees it (arrays of the shape of the times asked for).

    ``range`` m; ``radial_velocity`` = (v_target - v_antenna) . u, m/s, positive =
    moving apart; ``azimuth_deg``/``elevation_deg`` in the antenna frame;
    ``los`` = u, the world unit vector radar -> target; ``ego_radial_velocity`` =
    v_antenna . u (so a parked object shows ``radial_velocity = -ego_radial_velocity``);
    ``ground_radial_velocity`` = v_target . u (zero for anything parked);
    ``ground_velocity`` = v_target; ``relative_position`` in the antenna frame.
    """

    range: np.ndarray
    radial_velocity: np.ndarray
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    los: np.ndarray
    ego_radial_velocity: np.ndarray
    ground_radial_velocity: np.ndarray
    ground_velocity: np.ndarray
    relative_position: np.ndarray


def relative_geometry(
    platform: Platform, positions, velocities, t, state: PlatformState | None = None
) -> RelativeGeometry:
    """Radar-relative geometry of world points (``positions``, ``velocities``: ``(..., 3)``,
    broadcast against ``t``) at times ``t``. Pass ``state`` to reuse a platform evaluation."""
    s = platform.state(t) if state is None else state
    d = np.asarray(positions, float) - s.antenna_position
    rng = np.linalg.norm(d, axis=-1)
    u = d / np.maximum(rng, 1e-300)[..., None]
    vt = np.broadcast_to(np.asarray(velocities, float), d.shape)
    ego = np.sum(s.antenna_velocity * u, axis=-1)
    gnd = np.sum(vt * u, axis=-1)
    rel = _mv(_swap(s.antenna_rotation), d)
    az, el = az_el_from_direction(rel)
    return RelativeGeometry(rng, gnd - ego, az, el, u, ego, gnd, vt, rel)


def pulse_geometry(platform: Platform, targets, wf, t0: float = 0.0) -> list[RelativeGeometry]:
    """Geometry of each world target at the start of every recorded pulse/chirp of a dwell
    starting at ``t0`` (arrays of length ``wf.raw_shape[1]``, in recording order)."""
    from .simulate import sample_times

    t = sample_times(wf, t0)[0][:, 0]
    s = platform.state(t)
    out = []
    for tg in targets:
        p, v = as_world_target(tg).state(t)
        out.append(relative_geometry(platform, p, v, t, s))
    return out


def stationary_radial_velocity(platform: Platform, t, az_deg, el_deg=0.0) -> np.ndarray:
    """Radial velocity a *stationary* object at (azimuth, elevation) shows: ``-v_antenna . u``.

    This is the "clutter ridge": every parked car, wall and lamp post lies on it.
    """
    u_world = platform.antenna_to_world(direction_from_az_el(az_deg, el_deg), t)
    return -np.sum(platform.antenna_velocity(t) * u_world, axis=-1)


def ground_radial_velocity(radial_velocity, az_deg, el_deg, platform: Platform, t) -> np.ndarray:
    """Ego-compensate a measured radial velocity: ``v_r + v_antenna . u`` (zero for parked objects)."""
    return np.asarray(radial_velocity, float) - stationary_radial_velocity(platform, t, az_deg, el_deg)


@dataclass
class RelativeTruth(Target):
    """A :class:`~radarbench.simulate.Target` (range, radial velocity relative to the radar,
    azimuth, elevation) plus the world-frame truth: ``ground_velocity`` (ENU vector),
    ``ground_radial_velocity`` (= v_target . u), ``ego_radial_velocity`` (= v_radar . u),
    ``position`` (ENU) and ``radar_velocity``: the antenna's own velocity in the
    antenna frame, which is what turns a *measured* (radial velocity, azimuth)
    into a ground radial velocity (:meth:`ground_radial_from`)."""

    ground_velocity: tuple = (0.0, 0.0, 0.0)
    ground_radial_velocity: float = 0.0
    ego_radial_velocity: float = 0.0
    position: tuple = (0.0, 0.0, 0.0)
    radar_velocity: tuple = (0.0, 0.0, 0.0)

    def ground_radial_from(
        self, radial_velocity: float, azimuth_deg: float, elevation_deg: float | None = None
    ) -> float:
        """Ego-compensate a measurement: ``v_r + v_radar . u(az, el)``; the elevation defaults
        to the true one (a radar that measures azimuth only)."""
        el = self.elevation_deg if elevation_deg is None or not math.isfinite(elevation_deg) else elevation_deg
        u = direction_from_az_el(azimuth_deg, el)
        return float(radial_velocity + np.dot(np.asarray(self.radar_velocity, float), u))


class RelativeTarget:
    """A world target seen from a moving platform, ready for :func:`radarbench.simulate_frame`.

    ``at(t)`` gives its polar state relative to the radar (a :class:`RelativeTruth`);
    ``trajectory(t)`` gives ``(range, ux, uz)`` at every sample time, so the echo
    follows the platform's and the target's true motion through the dwell.
    ``visible(t)``: present, in front of the antenna (behind it the back of the
    antenna blocks the echo), inside ``field_of_view_deg`` (full azimuth width,
    None = the whole front half-space) and not hidden behind any of ``blockers``.
    """

    def __init__(self, target, platform: Platform, blockers: Sequence = (), field_of_view_deg: float | None = None):
        self.target = as_world_target(target)
        self.platform = platform
        self.blockers = tuple(blockers)
        self.field_of_view_deg = field_of_view_deg
        self._cache = None

    @property
    def label(self) -> str:
        return self.target.label

    @property
    def rcs(self) -> float:
        return self.target.rcs

    @property
    def snr_db(self):
        return self.target.snr_db

    def geometry(self, t) -> RelativeGeometry:
        t = np.asarray(t, float)
        key = (t.shape, float(t.flat[0]) if t.size else 0.0, float(t.flat[-1]) if t.size else 0.0)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        p, v = self.target.state(t)
        g = relative_geometry(self.platform, p, v, t)
        self._cache = (key, g)
        return g

    def at(self, t: float) -> RelativeTruth:
        g = self.geometry(float(t))
        p, _ = self.target.state(float(t))
        s = self.platform.state(float(t))
        v_ant = _mv(_swap(s.antenna_rotation), s.antenna_velocity)
        return RelativeTruth(
            float(g.range),
            float(g.radial_velocity),
            float(g.azimuth_deg),
            self.rcs,
            self.snr_db,
            self.label,
            float(g.elevation_deg),
            0.0,
            tuple(map(float, g.ground_velocity)),
            float(g.ground_radial_velocity),
            float(g.ego_radial_velocity),
            tuple(map(float, p)),
            tuple(map(float, v_ant)),
        )

    def trajectory(self, t):
        # the same numbers as geometry(t), without the angles the simulator does not need
        t = np.asarray(t, float)
        p, _ = self.target.state(t)
        s = self.platform.state(t)
        d = p - s.antenna_position
        r = np.linalg.norm(d, axis=-1)
        rel = _mv(_swap(s.antenna_rotation), d)
        return r, rel[..., 0] / r, rel[..., 2] / r

    def level_position(self, t) -> np.ndarray:
        """Target position relative to the antenna in the *level* frame (y = boresight's compass
        direction, z = world up): what a two-ray multipath model needs (heights stay heights)."""
        p, _ = self.target.state(t)
        return _mv(_swap(self.platform.level_rotation(t)), p - self.platform.antenna_position(t))

    def visible(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        ok = self.target.present(t)
        p, _ = self.target.state(t)
        rel = self.platform.point_world_to_antenna(p, t)
        ok = ok & (rel[..., 1] > 0)
        if self.field_of_view_deg is not None:
            ok = ok & (np.abs(np.degrees(np.arctan2(rel[..., 0], rel[..., 1]))) <= self.field_of_view_deg / 2)
        if self.blockers:
            p, _ = self.target.state(t)
            ok = ok & line_of_sight(self.platform.antenna_position(t), p, self.blockers)
        return ok


def relative_targets(
    targets, platform: Platform, t: float | None = None, blockers: Sequence = (), field_of_view_deg: float | None = None
) -> list:
    """Wrap world targets for a radar on ``platform``.

    World targets are :class:`WorldTarget`, :class:`~radarbench.simulate.CartesianTarget`
    (x, y, z = East, North, Up) or :class:`Platform` objects. A polar
    :class:`~radarbench.simulate.Target` is already relative to the radar and is
    passed through unchanged. With ``t`` (e.g. the dwell middle) only targets
    visible at ``t`` are kept (see :meth:`RelativeTarget.visible`).
    """
    out = []
    for tg in targets:
        if isinstance(tg, (Target, RelativeTarget)):
            out.append(tg)
            continue
        rt = RelativeTarget(tg, platform, blockers, field_of_view_deg)
        if t is None or bool(rt.visible(t)):
            out.append(rt)
    return out


# ---------------------------------------------------------------------------
# occlusion: simple blocking shapes and a line-of-sight test
# ---------------------------------------------------------------------------
# Each shape returns the interval [s_in, s_out] of the segment p0 + s (p1 - p0)
# (s from 0 to 1) that lies inside it (s_in > s_out = no intersection).


def _quadratic_interval(a, b, c):
    disc = b * b - 4 * a * c
    ok = (disc >= 0) & (a > 0)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    aa = np.where(a > 0, a, 1.0)
    s_in, s_out = (-b - sq) / (2 * aa), (-b + sq) / (2 * aa)
    return np.where(ok, s_in, np.inf), np.where(ok, s_out, -np.inf)


@dataclass
class Box:
    """A box (a parked truck, a building) with ``centre`` (ENU), ``size`` (width along its x,
    length along its y, height) and a ``yaw_deg`` turn about the vertical."""

    centre: Sequence[float]
    size: Sequence[float]
    yaw_deg: float = 0.0

    def interval(self, p0, p1):
        """Slab method (Kay & Kajiya): intersect the segment with the three pairs of faces."""
        R = rot_z(math.radians(self.yaw_deg))
        q0 = _mv(R.T, np.asarray(p0, float) - _vec(self.centre))
        q1 = _mv(R.T, np.asarray(p1, float) - _vec(self.centre))
        d = q1 - q0
        half = 0.5 * _vec(self.size)
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = (-half - q0) / d, (half - q0) / d
        inside = np.abs(q0) <= half  # for d == 0: the slab is all-or-nothing
        lo = np.where(d == 0, np.where(inside, -np.inf, np.inf), np.minimum(ta, tb))
        hi = np.where(d == 0, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb))
        return lo.max(axis=-1), hi.min(axis=-1)


@dataclass
class Sphere:
    centre: Sequence[float]
    radius: float

    def interval(self, p0, p1):
        p0 = np.asarray(p0, float)
        d = np.asarray(p1, float) - p0
        m = p0 - _vec(self.centre)
        return _quadratic_interval(np.sum(d * d, -1), 2 * np.sum(m * d, -1), np.sum(m * m, -1) - self.radius**2)


@dataclass
class Cylinder:
    """A vertical cylinder (a pole, a tree trunk, a tank) at ``centre`` (x, y), from ``z_min`` to ``z_max``."""

    centre: Sequence[float]
    radius: float
    z_min: float = 0.0
    z_max: float = 10.0

    def interval(self, p0, p1):
        p0 = np.asarray(p0, float)
        d = np.asarray(p1, float) - p0
        c = _vec(self.centre)
        m = p0[..., :2] - c[:2]
        s_in, s_out = _quadratic_interval(
            np.sum(d[..., :2] ** 2, -1), 2 * np.sum(m * d[..., :2], -1), np.sum(m * m, -1) - self.radius**2
        )
        dz, z0 = d[..., 2], p0[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = (self.z_min - z0) / dz, (self.z_max - z0) / dz
        inside = (z0 >= self.z_min) & (z0 <= self.z_max)
        lo = np.where(dz == 0, np.where(inside, -np.inf, np.inf), np.minimum(ta, tb))
        hi = np.where(dz == 0, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb))
        # vertical segments (no horizontal motion) are inside the circle or not
        flat = np.sum(d[..., :2] ** 2, -1) == 0
        in_circle = np.sum(m * m, -1) <= self.radius**2
        s_in = np.where(flat, np.where(in_circle, -np.inf, np.inf), s_in)
        s_out = np.where(flat, np.where(in_circle, np.inf, -np.inf), s_out)
        return np.maximum(s_in, lo), np.minimum(s_out, hi)


def line_of_sight(radar_positions, target_positions, blockers: Sequence, margin: float = 1e-6) -> np.ndarray:
    """True where the straight line radar -> target is clear of every blocker.

    The segment is blocked when a shape's inside interval overlaps ``(margin, 1 - margin)``,
    so a target sitting *on* a blocker's surface (a reflector on a wall) is not hidden by it.
    Diffraction around edges is ignored: a hidden target is simply not there.
    """
    p0 = np.asarray(radar_positions, float)
    p1 = np.asarray(target_positions, float)
    clear = np.ones(np.broadcast_shapes(p0.shape, p1.shape)[:-1], dtype=bool)
    for b in blockers:
        s_in, s_out = b.interval(p0, p1)
        lo, hi = np.maximum(s_in, margin), np.minimum(s_out, 1 - margin)
        clear &= ~(lo < hi)
    return clear


# ---------------------------------------------------------------------------
# conditions that change over time
# ---------------------------------------------------------------------------


@dataclass
class Schedule:
    """A quantity that changes with time (rain rate, sea state, wind): values at ``times``,
    ``kind='linear'`` (ramps between them) or ``'step'`` (holds each value until the next
    time). Before the first / after the last time the end value is held."""

    times: Sequence[float]
    values: Sequence[float]
    kind: str = "linear"

    def __post_init__(self):
        self.times = np.asarray(self.times, float).ravel()
        self.values = np.asarray(self.values, float).ravel()
        if self.times.size != self.values.size or self.times.size == 0:
            raise ValueError("need one value per time")
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("times must increase")
        if self.kind not in ("linear", "step"):
            raise ValueError("kind must be 'linear' or 'step'")

    def __call__(self, t):
        t = np.asarray(t, float)
        if self.kind == "linear":
            out = np.interp(t, self.times, self.values)
        else:
            i = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, self.times.size - 1)
            out = self.values[i]
        return float(out) if out.ndim == 0 else out


class TimeVarying:
    """Wrap a simulation effect so some of its settings follow :class:`Schedule` s.

    ``TimeVarying(RainClutter(...), rain_rate_mm_h=Schedule([0, 10], [0, 25]))`` sets
    ``rain_rate_mm_h`` at the middle of every dwell, then lets the effect render.
    When a value changes, a cached clutter map (``_state``) is rebuilt so new
    sigma0 values take effect. Works with the ``effects=[...]`` hook of
    :func:`radarbench.simulate_frame` (it offers exactly the methods the wrapped
    effect has).
    """

    def __init__(self, effect, **schedules):
        self.effect = effect
        self.schedules = schedules
        for name in schedules:
            if not hasattr(effect, name):
                raise AttributeError(f"{type(effect).__name__} has no setting {name!r}")

    def values(self, t: float) -> dict:
        return {k: s(t) if callable(s) else s for k, s in self.schedules.items()}

    def apply(self, t: float) -> None:
        changed = False
        for k, v in self.values(t).items():
            if getattr(self.effect, k) != v:
                setattr(self.effect, k, v)
                changed = True
        cache = getattr(self.effect, "_state", None)
        if changed and isinstance(cache, dict):
            cache.clear()

    def __getattr__(self, name):
        if name in ("scatterers", "echo"):
            inner = getattr(self.effect, name)  # AttributeError if the effect lacks it

            def call(wf, t0=0.0, *args, **kw):
                self.apply(t0 + wf.dwell_time / 2)
                return inner(wf, t0, *args, **kw)

            return call
        raise AttributeError(name)


# ---------------------------------------------------------------------------
# scoring ground velocity, and benchmark scenarios with a moving radar
# ---------------------------------------------------------------------------


def ground_velocity_error(truth, velocity_error: float, angle_error_deg: float = 0.0) -> float:
    """Ground radial velocity error of one matched detection (estimate minus truth), m/s.

    The detection measured ``v = truth.velocity + velocity_error`` at azimuth
    ``truth.angle_deg + angle_error_deg``. Ego-compensating it with the radar's
    own (known) velocity gives ``v + v_radar . u(measured azimuth)``; subtract the
    true ground radial velocity. An azimuth error therefore shows up here (a wrong
    line of sight takes away the wrong part of the radar's speed) even when the
    Doppler itself is perfect. NaN when ``truth`` has no platform information.
    """
    if not hasattr(truth, "radar_velocity") or not math.isfinite(velocity_error):
        return float("nan")
    da = angle_error_deg if math.isfinite(angle_error_deg) else 0.0
    est = truth.ground_radial_from(truth.velocity + velocity_error, truth.angle_deg + da)
    return est - truth.ground_radial_velocity


def ground_velocity_summary(scores, truth_lists) -> dict:
    """``ground_velocity_rmse`` / ``ground_velocity_bias`` (m/s) over a run.

    ``scores``: :class:`radarbench.bench.FrameScore` list (``run.scores``);
    ``truth_lists``: the scored truth of each frame (``run.truth``), as
    :class:`RelativeTruth` objects.
    """
    errs = []
    for sc, truth in zip(scores, truth_lists):
        by_label = {getattr(t, "label", None): t for t in (truth or [])}
        for lab, e in sc.errors.items():
            t = by_label.get(lab)
            if e.matched and t is not None:
                errs.append(ground_velocity_error(t, e.velocity_error, e.angle_error))
    v = np.asarray([x for x in errs if math.isfinite(x)])
    return {
        "ground_velocity_rmse": float(np.sqrt(np.mean(v**2))) if v.size else float("nan"),
        "ground_velocity_bias": float(np.mean(v)) if v.size else float("nan"),
        "n_ground": int(v.size),
    }


from .bench import Scenario  # noqa: E402  (bench builds on simulate; platform builds on both)


@dataclass
class MovingRadarScenario(Scenario):
    """A :class:`radarbench.bench.Scenario` whose radar rides on a :class:`Platform`.

    ``targets`` are world objects (:class:`WorldTarget`, ``CartesianTarget`` read
    as East/North/Up, or a moving :class:`Platform`). Each frame keeps the targets
    that are present, in front of the antenna, inside ``field_of_view_deg`` and not
    hidden by ``blockers`` at mid-dwell. Truth is a list of :class:`RelativeTruth`
    (radial velocity relative to the radar *and* ground velocity). By default
    every target is scored, parked ones too: seen from a moving radar they are
    not at zero Doppler.

    ``scan``: an optional :class:`radarbench.scanning.Scan` (a rotating antenna on
    the platform). Its pointing is relative to the antenna mount; a target is in
    a frame's truth only while it is inside the beam (``|offset| <= beamwidth / 2``),
    and its truth azimuth and ``radar_velocity`` are then given in the rotating
    beam's frame (what the array measures). Surface clutter driven by the
    platform follows the beam's pointing.
    """

    platform: Platform | None = None
    blockers: Sequence = ()
    field_of_view_deg: float | None = None
    scan: object = None

    def __post_init__(self):
        super().__post_init__()
        if self.platform is None:
            raise ValueError(f"scenario {self.name!r}: a MovingRadarScenario needs platform=")

    @property
    def scored_labels(self) -> list[str]:
        if self.score_labels is not None:
            return list(self.score_labels)
        return [t.label for t in self.targets]

    def _visible(self, t: float) -> list:
        return relative_targets(self.targets, self.platform, t, self.blockers, self.field_of_view_deg)

    def _beam_truth(self, tr: RelativeTruth, t: float):
        """Truth in the rotating beam's frame, or None when outside the beam."""
        off = float(self.scan.offset(t, tr.angle_deg))
        if abs(off) > self.scan.beamwidth_deg / 2:  # outside the one-way 3 dB width (two-way -6 dB)
            return None
        p = 0.0 if self.scan.mode == "electronic" else float(self.scan.pointing(t))
        v = rot_z(math.radians(p)) @ np.asarray(tr.radar_velocity)  # antenna -> beam frame (beam turned cw by p)
        tr.angle_deg = off if self.scan.mode != "electronic" else tr.angle_deg
        tr.radar_velocity = tuple(map(float, v))
        return tr

    def truth_at(self, t: float) -> list:
        """Every visible object's :class:`RelativeTruth` at time ``t``."""
        out = [rt.at(t) for rt in self._visible(t)]
        if self.scan is not None:
            out = [x for x in (self._beam_truth(tr, t) for tr in out) if x is not None]
        return out

    def _point_clutter(self, t: float) -> None:
        """Turn platform-driven clutter to where a rotating beam points at time ``t``."""
        base = self.__dict__.setdefault("_clutter_base", {})
        p = 0.0 if self.scan.mode == "electronic" else float(self.scan.pointing(t))
        for e in self.effects:
            pv = getattr(e, "platform_velocity", None)
            if isinstance(pv, Platform):
                b = base.setdefault(id(e), pv)
                y, pt, r = b.mount_deg
                e.platform_velocity = b.mounted(y - p, pt, r, b.lever_arm)

    def frames_full(self, n_frames=None):
        """Yield ``(t, raw, scored_truth, all_truth)`` like :meth:`Scenario.frames_full`."""
        import warnings

        from .simulate import simulate_frame

        keep = set(self.scored_labels)
        rng = np.random.default_rng(self.seed)
        n = self.n_frames if n_frames is None else min(n_frames, self.n_frames)
        for k in range(n):
            t0 = k * self.frame_period
            tm = t0 + self.waveform.dwell_time / 2
            rel = self._visible(tm)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if self.scan is None:
                    raw = simulate_frame(self.waveform, rel, self.hardware, t0=t0, rng=rng, effects=self.effects)
                else:
                    from .scanning import scan_effects

                    self._point_clutter(tm)
                    raw = simulate_frame(
                        self.waveform,
                        [],
                        self.hardware,
                        t0=t0,
                        rng=rng,
                        effects=scan_effects(self.scan, rel, self.effects),
                    )
            all_truth = self.truth_at(tm)
            yield tm, raw, [x for x in all_truth if x.label in keep], all_truth

    _frames_full = frames_full
