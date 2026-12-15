"""Where the radar was, and where it was looking: platform tracks, beams and scenes.

First principles
----------------
A SAR image is built from many echoes recorded at *different places*. To focus
them we must know, for every pulse (or chirp), where the antenna was in 3-D
and when. That is all a :class:`Track` holds: an ``(N, 3)`` array of positions
(x right, y boresight, z up, metres) and an ``(N,)`` array of timestamps.

* A coffee-can **rail** is a track whose positions step along x and whose
  timestamps jump (the radar stops, records, then moves).
* A **linear flight** (car, aircraft, drone) has positions ``p0 + v t``.
* A **circular** track (turntable, orbiting drone) keeps the scene centre in view
  from every side, which is the classic spotlight geometry.
* A **measured** track is what a GPS/IMU says the platform did; the true path
  differs by small errors. Those errors are what autofocus exists to fix,
  because a path error of only lambda/8 along the line of sight already shifts
  the echo phase by 90 degrees (the path is travelled twice).

The **beam** decides which part of the ground is lit by each pulse. In
*stripmap* the beam stays fixed relative to the track (pointing broadside, or
*squinted* forwards/backwards), so the image is a strip as long as the track. In
*spotlight* the beam is steered to keep one scene centre lit, which lengthens the
time each scatterer is seen and so sharpens cross-range resolution beyond what a
fixed beam allows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..simulate import CartesianTarget


@dataclass
class Track:
    """Antenna phase-centre positions ``(N, 3)`` in metres and timestamps ``(N,)`` in seconds.

    The timestamp of pulse n is when its first ADC sample (FMCW) or its
    transmission (pulsed) happens. :meth:`position_at` interpolates between
    pulses, which is how motion *during* a chirp is modelled.
    """

    positions: np.ndarray
    times: np.ndarray
    label: str = ""

    def __post_init__(self):
        p = np.asarray(self.positions, dtype=float)
        if p.ndim == 1:  # x only
            p = np.column_stack([p, np.zeros_like(p), np.zeros_like(p)])
        if p.ndim != 2 or p.shape[1] not in (2, 3):
            raise ValueError("positions must be (N, 3) metres (or (N,) x-positions along a rail)")
        if p.shape[1] == 2:
            p = np.column_stack([p, np.zeros(len(p))])
        t = np.asarray(self.times, dtype=float).ravel()
        if len(t) != len(p):
            raise ValueError("need one timestamp per position")
        if len(t) > 1 and np.any(np.diff(t) <= 0):
            raise ValueError("timestamps must increase")
        self.positions, self.times = p, t

    # ---- constructors ------------------------------------------------------
    @classmethod
    def rail(cls, x_positions, y: float = 0.0, z: float = 0.0, dwell_s: float = 1.0) -> "Track":
        """A stop-and-go rail along x (the coffee-can geometry); one position every ``dwell_s``."""
        x = np.asarray(x_positions, dtype=float)
        return cls(np.column_stack([x, np.full_like(x, y), np.full_like(x, z)]),
                   np.arange(len(x)) * dwell_s, "rail")

    @classmethod
    def linear(cls, start, velocity, n: int, pri: float) -> "Track":
        """Straight flight ``p(t) = start + velocity * t``, one pulse every ``pri`` seconds."""
        t = np.arange(n) * pri
        return cls(np.asarray(start, float)[None, :] + t[:, None] * np.asarray(velocity, float)[None, :],
                   t, "linear")

    @classmethod
    def circular(cls, centre, radius: float, height: float, n: int, pri: float,
                 start_deg: float = -90.0, span_deg: float = 360.0) -> "Track":
        """Circle of ``radius`` at ``height`` around ``centre``; angle 0 deg is +x, -90 deg is -y
        (straight in front of a scene at +y). ``span_deg`` < 360 gives an arc."""
        t = np.arange(n) * pri
        a = np.radians(start_deg + span_deg * np.arange(n) / max(n - 1, 1))
        c = np.asarray(centre, float)
        p = np.column_stack([c[0] + radius * np.cos(a), c[1] + radius * np.sin(a), np.full(n, height)])
        return cls(p, t, "circular")

    @classmethod
    def from_platform(cls, platform, times, label: str = "platform") -> "Track":
        """Antenna phase-centre positions of a :class:`radarbench.platform.Platform` at ``times``
        (one per pulse). The SAR frame is the platform's world frame (x East, y North, z up),
        so lever arm, attitude and turns are all in the track."""
        return platform.to_track(times, label)

    def perturbed(self, sigma_m: float = 0.0, quadratic_m: float = 0.0, axis: int = 1,
                  corr_pulses: float = 0.0, rng=None) -> "Track":
        """The *true* path of a platform that meant to fly this track but wandered.

        ``quadratic_m`` is a smooth bow (peak deviation at the ends, zero mid-track),
        like a slow drift; ``sigma_m`` adds random jitter (low-pass filtered over
        ``corr_pulses`` pulses if > 0, like real vibration). ``axis`` 1 = along
        boresight (y), the direction that hurts most: it changes every range.
        """
        rng = np.random.default_rng(rng)
        n = len(self.times)
        u = np.linspace(-1, 1, n)
        err = quadratic_m * u**2
        if sigma_m > 0:
            w = rng.standard_normal(n)
            if corr_pulses > 0:
                k = np.exp(-0.5 * (np.arange(-4 * corr_pulses, 4 * corr_pulses + 1) / corr_pulses) ** 2)
                w = np.convolve(w, k / np.sqrt(np.sum(k**2)), mode="same")
            err = err + sigma_m * w / max(np.std(w), 1e-12)
        p = self.positions.copy()
        p[:, axis] += err
        return Track(p, self.times.copy(), self.label + "+errors")

    # ---- derived -------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.times)

    @property
    def x(self) -> np.ndarray:
        return self.positions[:, 0]

    @property
    def velocities(self) -> np.ndarray:
        """Velocity at each pulse, m/s (finite differences of position over time)."""
        if len(self) < 2:
            return np.zeros_like(self.positions)
        return np.gradient(self.positions, self.times, axis=0)

    @property
    def speed(self) -> float:
        """Mean platform speed along the track, m/s (path length / elapsed time)."""
        if len(self) < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(self.positions, axis=0), axis=1)) / np.ptp(self.times))

    @property
    def velocity_x(self) -> float:
        """Mean velocity along +x, m/s, *with its sign*: positive if the platform moved towards
        +x (left to right, seen from behind the radar looking down-range), negative if it moved
        towards -x. Unlike :attr:`speed`, the sign is kept, because the direction of travel
        decides which way a moving target is displaced (:func:`~radarbench.sar.moving_target_shift`).
        """
        if len(self) < 2 or np.ptp(self.times) == 0:
            return 0.0
        return float((self.positions[-1, 0] - self.positions[0, 0]) / (self.times[-1] - self.times[0]))

    @property
    def length(self) -> float:
        """Synthetic-aperture length: path length plus one step (each position 'owns' one step)."""
        if len(self) < 2:
            return 0.0
        steps = np.linalg.norm(np.diff(self.positions, axis=0), axis=1)
        return float(np.sum(steps) + np.mean(steps))

    @property
    def spacing(self) -> float:
        """Largest distance between consecutive positions, m (must be <= lambda/4 for a full beam)."""
        if len(self) < 2:
            return float("nan")
        return float(np.max(np.linalg.norm(np.diff(self.positions, axis=0), axis=1)))

    def is_straight_uniform(self, tol: float = 1e-3) -> bool:
        """True for a straight, evenly spaced track along x at constant y, z (what omega-k needs)."""
        if len(self) < 3:
            return False
        d = np.diff(self.positions, axis=0)
        step = np.mean(d[:, 0])
        return bool(abs(step) > 0 and np.all(np.abs(d[:, 0] - step) < tol * abs(step))
                    and np.ptp(self.positions[:, 1]) < tol * abs(step) * 10
                    and np.ptp(self.positions[:, 2]) < tol * abs(step) * 10)

    def position_at(self, t) -> np.ndarray:
        """Position at arbitrary times (linear interpolation / extrapolation), shape ``t.shape + (3,)``."""
        t = np.asarray(t, dtype=float)
        if len(self) == 1:
            return np.broadcast_to(self.positions[0], t.shape + (3,)).copy()
        v = self.velocities
        idx = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self) - 1)
        dt = t - self.times[idx]
        return self.positions[idx] + dt[..., None] * v[idx]

    def angular_span(self, point) -> float:
        """Angle (rad) the track subtends as seen from ``point``: the Delta-theta in
        ``lambda / (4 sin(Delta-theta / 2))``."""
        q = np.asarray(point, float)
        if len(q) == 2:
            q = np.array([q[0], q[1], 0.0])
        u = self.positions - q[None, :]
        az = np.unwrap(np.arctan2(u[:, 1], u[:, 0]))
        return float(np.ptp(az))


def rail_track(positions_x, positions_y=None) -> Track:
    """Track from the legacy ``positions_x`` / ``positions_y`` arguments (or pass a Track through)."""
    if isinstance(positions_x, Track):
        return positions_x
    x = np.asarray(positions_x, dtype=float)
    y = np.zeros_like(x) if positions_y is None else np.asarray(positions_y, float)
    return Track(np.column_stack([x, y, np.zeros_like(x)]), np.arange(len(x), dtype=float), "rail")


# --------------------------------------------------------------------------
# antenna beam
# --------------------------------------------------------------------------


@dataclass
class Beam:
    """Two-way antenna beam that weights each echo by where the target sits in the beam.

    ``mode='stripmap'``: the beam points along boresight (+y) rotated by
    ``squint_deg`` towards +x (forward-squint for a platform flying +x).
    ``mode='spotlight'``: the beam is steered to ``scene_centre`` for every pulse.
    ``beamwidth_deg`` is the *two-way* 3 dB width (transmit and receive together):
    the pattern is Gaussian, ``exp(-4 ln2 * (angle / beamwidth)^2)`` in power, so a
    target ``beamwidth/2`` off the beam centre comes back 3 dB weaker. A Gaussian is
    a good model of a real main lobe that keeps the maths simple. ``None`` = isotropic.
    """

    beamwidth_deg: float | None = None
    mode: str = "stripmap"
    squint_deg: float = 0.0
    scene_centre: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if self.mode not in ("stripmap", "spotlight"):
            raise ValueError("Beam mode must be 'stripmap' or 'spotlight'")

    def pointing(self, platform: np.ndarray) -> np.ndarray:
        """Unit pointing vectors ``(..., 3)`` for platform positions ``(..., 3)``."""
        if self.mode == "spotlight":
            d = np.asarray(self.scene_centre, float) - platform
            return d / np.linalg.norm(d, axis=-1, keepdims=True)
        s = math.radians(self.squint_deg)
        return np.broadcast_to(np.array([math.sin(s), math.cos(s), 0.0]), platform.shape)

    def gain(self, platform: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Two-way *amplitude* weight (1 at beam centre) for each platform/target pair."""
        if self.beamwidth_deg is None:
            return np.ones(np.broadcast_shapes(platform.shape, target.shape)[:-1])
        los = target - platform
        los = los / np.linalg.norm(los, axis=-1, keepdims=True)
        cosang = np.clip(np.sum(los * self.pointing(platform), axis=-1), -1, 1)
        ang = np.degrees(np.arccos(cosang))
        return np.exp(-2 * math.log(2) * (ang / self.beamwidth_deg) ** 2)  # amplitude: half the dB of power


# --------------------------------------------------------------------------
# scatterers
# --------------------------------------------------------------------------


def as_scatterers(scatterers) -> list[CartesianTarget]:
    """Accept ``(x, y, snr_db)`` / ``(x, y, z, snr_db)`` tuples or CartesianTarget objects."""
    out = []
    for s in scatterers:
        if isinstance(s, CartesianTarget):
            out.append(s)
        elif len(s) == 3:
            out.append(CartesianTarget(x=float(s[0]), y=float(s[1]), snr_db=float(s[2])))
        elif len(s) == 4:
            out.append(CartesianTarget(x=float(s[0]), y=float(s[1]), z=float(s[2]), snr_db=float(s[3])))
        else:
            raise ValueError("scatterers are (x, y, snr_db), (x, y, z, snr_db) or CartesianTarget")
    return out


def extended_target(kind: str, centre, size, snr_db: float, spacing: float, rng=None,
                    random_phase: bool = True) -> list[CartesianTarget]:
    """An extended object as many point scatterers ('facets') spaced ``spacing`` apart.

    Real surfaces are made of countless small reflectors. Packed closer than a
    resolution cell, their echoes add with effectively random phases, which is
    what makes radar images grainy ("speckle"). ``kind``: ``'line'`` (a wall,
    ``size`` = length along x), ``'rect'`` (a patch, ``size`` = (wx, wy)) or
    ``'disk'`` (radius ``size``). ``snr_db`` is per facet. Random phases are
    modelled as tiny sub-wavelength range offsets drawn by ``rng``.
    """
    rng = np.random.default_rng(rng)
    cx, cy = float(centre[0]), float(centre[1])
    if kind == "line":
        xs = np.arange(-size / 2, size / 2 + 1e-9, spacing)
        pts = [(cx + x, cy) for x in xs]
    elif kind == "rect":
        wx, wy = size
        pts = [(cx + x, cy + y) for x in np.arange(-wx / 2, wx / 2 + 1e-9, spacing)
               for y in np.arange(-wy / 2, wy / 2 + 1e-9, spacing)]
    elif kind == "disk":
        g = np.arange(-size, size + 1e-9, spacing)
        pts = [(cx + x, cy + y) for x in g for y in g if x * x + y * y <= size * size]
    else:
        raise ValueError("kind must be 'line', 'rect' or 'disk'")
    jitter = rng.uniform(-0.5, 0.5, (len(pts), 2)) * spacing * 0.3 if random_phase else np.zeros((len(pts), 2))
    return [CartesianTarget(x=x + j[0], y=y + j[1], snr_db=snr_db) for (x, y), j in zip(pts, jitter)]
