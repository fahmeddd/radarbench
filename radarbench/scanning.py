"""Scanning beams: a rotating or electronically stepped antenna, and what it does to the data.

First principles
----------------
A search radar's antenna does not look everywhere at once. Its *beam* is a
narrow cone (a few degrees wide or less) and the radar sweeps it around:

* **Mechanical rotation** (a marine or airport radar): the antenna turns at a
  steady rate, ``rpm`` revolutions per minute, so the pointing direction is
  ``az(t) = az0 +/- 360 deg x rpm / 60 x t``. A *sector* scan sweeps back and
  forth between two limits instead of going all the way round.
* **Electronic step-scan** (a phased array): the beam jumps between a list of
  positions and *dwells* (stays still) at each one for a set time.

The **beam pattern** says how strongly the antenna transmits (and receives) in
a direction that is ``d`` degrees away from where it points. Its one-way 3 dB
beamwidth ``theta3`` is the width at which the one-way *power* has dropped to
half. Two models are offered:

* Gaussian: one-way power ``G(d) = exp(-4 ln2 (d / theta3)^2)`` (no sidelobes).
* sinc (a uniformly lit aperture): one-way voltage
  ``sinc(0.8859 d / theta3)``, power ``sinc^2`` (first sidelobe -13.3 dB).

The same antenna transmits and receives, so an echo is weighted twice: its
**two-way voltage gain** is the one-way *power* gain ``G(d)``, and its two-way
power gain is ``G(d)^2``. That is the *scan modulation*: as the beam sweeps past
a target, the echo's amplitude rises and falls following ``G``, so the target
appears only while the beam passes it. The two-way pattern is narrower than the
one-way one: for a Gaussian beam the two-way 3 dB width is ``theta3 / sqrt(2)``.

**Hits per scan.** A rotating beam passes over a target for
``theta3 / omega`` seconds (``omega`` = rotation rate in deg/s), so it receives

    hits_per_scan = theta3 / omega x PRF

pulses inside the one-way 3 dB width.

**Scan (beam-shape) loss.** The pulses near the edge of the beam are weaker
than at its centre. Averaging the two-way power ``G^2`` over the pulses within
``+-theta3 / 2`` gives, for a Gaussian beam and many pulses,

    L = 1 / [ sqrt(pi / (8 ln2)) erf(sqrt(2 ln2)) ] = 1.47 (1.67 dB),

Blake's classic "about 1.6 dB" beam-shape loss. A coherent processing interval
(CPI) spent on a moving beam adds up *voltages*, so its loss is
``|sum w_p g_p|^2 / |sum w_p|^2`` (``w`` = Doppler window, ``g`` = two-way
voltage gain at pulse ``p``); see :meth:`Scan.cpi_gain`.

**Where is the target?** A single-channel scanning radar measures azimuth from
*when* the echo was strongest: the centroid of the hits weighted by their power
(beam-splitting), or a parabola fitted to their log-power (exact for a Gaussian
beam). See :class:`PlotExtractor`.

How it plugs into the simulator
-------------------------------
:func:`simulate_scan` renders every target as a point scatterer whose
amplitude carries the per-pulse two-way gain (``Scatterers.pulse_gain``) through
the simulator's ``effects`` hook, so it works for every waveform family with no
change to :mod:`radarbench.simulate`. Other effects (clutter, multipath) can be
scan-modulated too (:class:`ScannedEffect`).

Conventions: azimuth is measured from ``+y`` (boresight / north) towards ``+x``
(starboard / east), in degrees, i.e. clockwise seen from above, the same as
``Target.angle_deg`` and ``CartesianTarget`` (``atan2(x, y)``). Clockwise
rotation means azimuth increases with time.

Limitations: the pattern is in azimuth only (a fan beam, wide in elevation);
the beam's rotation during one round trip (``2R/c x omega``, about 0.003 deg at
3 km and 24 rpm) is ignored; effects that only return a ready ``echo`` cube
cannot be scan-modulated (they are passed through unchanged).

References: Skolnik, *Introduction to Radar Systems* (3rd ed., 2001), ch. 2
(integration of pulses, hits per scan, beam-shape loss) and ch. 8 (phased
arrays: beam broadening and gain loss when steered); Blake, *Radar
Range-Performance Analysis* (1986) (beam-shape loss, about 1.6 dB); Barton,
*Radar Equations for Modern Radar* (2013) (beam-shape loss, coherent and
non-coherent); Mailloux, *Phased Array Antenna Handbook* (2nd ed., 2005).
See docs/scanning.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Iterator, Sequence

import numpy as np

from .budget import per_sample_snr
from .detection import Detection
from .simulate import Scatterers, _render_scatterers, sample_times, simulate_frame

__all__ = [
    "BeamPattern",
    "Scan",
    "Dwell",
    "ScanFrame",
    "ScannedTargets",
    "ScannedEffect",
    "simulate_scan",
    "beam_shape_loss_db",
    "blake_beam_shape_loss_db",
    "steering_loss_db",
    "Plot",
    "PlotExtractor",
    "ScanTracker",
    "polar_to_xy",
    "ppi_image",
    "wrap_deg",
]

_SINC_K = 0.88589  # sinc^2(x) = 1/2 at x = 0.44295: one-way 3 dB width of sinc(k d / theta3) is theta3


def wrap_deg(a):
    """Wrap angles to [-180, 180) degrees."""
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


# ===========================================================================
# beam pattern
# ===========================================================================


@dataclass(frozen=True)
class BeamPattern:
    """Antenna pattern versus angle off the beam axis.

    ``kind`` is ``"gaussian"`` or ``"sinc"``; ``beamwidth_deg`` is the one-way
    3 dB (half-power) width. All functions take the offset ``d`` in degrees and
    are 1 on the axis.
    """

    beamwidth_deg: float
    kind: str = "gaussian"

    def __post_init__(self):
        if self.beamwidth_deg <= 0:
            raise ValueError("beamwidth_deg must be positive")
        if self.kind not in ("gaussian", "sinc"):
            raise ValueError("kind must be 'gaussian' or 'sinc'")

    def one_way_voltage(self, d):
        x = np.asarray(d, dtype=float) / self.beamwidth_deg
        if self.kind == "gaussian":
            return np.exp(-2 * math.log(2) * x * x)
        return np.sinc(_SINC_K * x)  # numpy sinc = sin(pi x) / (pi x); negative in odd sidelobes

    def one_way_power(self, d):
        return self.one_way_voltage(d) ** 2

    def two_way_voltage(self, d):
        """Echo amplitude weight: transmit voltage x receive voltage (same antenna)."""
        return self.one_way_voltage(d) ** 2

    def two_way_power(self, d):
        return self.one_way_voltage(d) ** 4

    @property
    def two_way_beamwidth_deg(self) -> float:
        """Width where the two-way power is half (theta3 / sqrt(2) for a Gaussian beam)."""
        if self.kind == "gaussian":
            return self.beamwidth_deg / math.sqrt(2)
        # solve sinc^4(k x) = 1/2 by bisection
        lo, hi = 0.0, 0.5
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.sinc(_SINC_K * mid) ** 4 > 0.5:
                lo = mid
            else:
                hi = mid
        return 2 * lo * self.beamwidth_deg


def blake_beam_shape_loss_db() -> float:
    """Closed-form beam-shape loss of a Gaussian beam, many pulses within +-theta3/2: 1.67 dB."""
    a = math.sqrt(2 * math.log(2))
    return -10 * math.log10(math.sqrt(math.pi / (8 * math.log(2))) * math.erf(a))


def beam_shape_loss_db(
    pattern: BeamPattern | str = "gaussian",
    span: float = 1.0,
    n_hits: int | None = None,
    integration: str = "noncoherent",
    offset: float = 0.0,
) -> float:
    """Loss (positive dB) of integrating pulses spread across the beam instead of all at its peak.

    ``span`` is the integration span in beamwidths (1 = the pulses within
    +-theta3/2), ``n_hits`` the number of evenly spaced pulses (None = so many it
    is an integral), ``offset`` shifts the pulses by that many beamwidths.
    ``"noncoherent"`` averages two-way *power* (ideal non-coherent integration),
    ``"coherent"`` averages two-way *voltage* and squares the result.
    """
    p = BeamPattern(1.0, pattern) if isinstance(pattern, str) else BeamPattern(1.0, pattern.kind)
    n = 20001 if n_hits is None else int(n_hits)
    if n_hits is None:
        u = np.linspace(-span / 2, span / 2, n)
        w = np.ones(n)
        w[0] = w[-1] = 0.5  # trapezoid rule
    else:
        u = (np.arange(n) + 0.5) / n * span - span / 2
        w = np.ones(n)
    u = u + offset
    if integration == "noncoherent":
        g = np.sum(w * p.two_way_power(u)) / np.sum(w)
    elif integration == "coherent":
        g = (np.sum(w * p.two_way_voltage(u)) / np.sum(w)) ** 2
    else:
        raise ValueError("integration must be 'noncoherent' or 'coherent'")
    return float(-10 * math.log10(g))


def steering_loss_db(scan_angle_deg) -> float:
    """Two-way gain loss of a flat phased array steered off its normal, dB.

    The array's projected area shrinks as cos(theta): one-way power gain x cos,
    so the two-way power gain is cos^2 (loss 20 log10(1 / cos)).
    """
    c = np.cos(np.radians(np.asarray(scan_angle_deg, dtype=float)))
    return -20 * np.log10(np.maximum(c, 1e-12))


# ===========================================================================
# scan
# ===========================================================================


@dataclass(frozen=True)
class Dwell:
    """One coherent processing interval (CPI) of a scanning radar.

    ``t0`` is when it starts, ``t_mid`` its middle (the instant truth refers to),
    ``pointing_deg`` the beam direction at ``t_mid``; ``scan_index`` counts
    complete scans (rotations, sector sweeps or electronic frames) from 0 and
    ``beam_index`` is the electronic beam position (None for mechanical scans).
    """

    index: int
    t0: float
    t_mid: float
    pointing_deg: float
    scan_index: int
    beam_index: int | None = None


@dataclass
class Scan:
    """A scanning antenna: where the beam points at every instant, and its pattern.

    Build one with :meth:`rotating` (mechanical) or :meth:`step` (electronic).
    """

    pattern: BeamPattern
    mode: str = "mechanical"
    rpm: float = 24.0
    direction: str = "cw"
    sector_deg: tuple[float, float] | None = None
    start_deg: float = 0.0
    positions_deg: tuple = ()
    dwells_s: tuple = ()
    steering_loss: bool = True

    def __post_init__(self):
        if self.mode not in ("mechanical", "electronic"):
            raise ValueError("mode must be 'mechanical' or 'electronic'")
        if self.direction not in ("cw", "ccw"):
            raise ValueError("direction must be 'cw' (azimuth increases) or 'ccw'")
        if self.mode == "mechanical" and self.rpm <= 0:
            raise ValueError("rpm must be positive")
        if self.mode == "electronic":
            if not len(self.positions_deg):
                raise ValueError("an electronic scan needs positions_deg")
            if len(self.dwells_s) != len(self.positions_deg) or min(self.dwells_s) <= 0:
                raise ValueError("dwells_s must give a positive dwell for every position")
            self._starts = np.concatenate([[0.0], np.cumsum(self.dwells_s)])

    # ---- constructors ----------------------------------------------------
    @classmethod
    def rotating(
        cls,
        rpm: float,
        beamwidth_deg: float,
        pattern: str = "gaussian",
        direction: str = "cw",
        sector_deg: tuple[float, float] | None = None,
        start_deg: float | None = None,
    ) -> "Scan":
        """Mechanically rotating antenna.

        ``sector_deg=(a, b)`` sweeps back and forth over the sector that runs
        clockwise from ``a`` to ``b`` (a "sector scan"); None = full 360 deg
        rotation. ``start_deg`` is the pointing at t = 0 (default 0, or the sector
        edge the sweep starts from).
        """
        if sector_deg is not None:
            a, b = float(sector_deg[0]), float(sector_deg[1])
            if (b - a) % 360.0 == 0:
                raise ValueError("sector has zero width")
            sector_deg = (a, b)
            if start_deg is None:
                start_deg = a if direction == "cw" else b
        return cls(
            BeamPattern(beamwidth_deg, pattern),
            "mechanical",
            float(rpm),
            direction,
            sector_deg,
            0.0 if start_deg is None else float(start_deg),
        )

    @classmethod
    def step(
        cls,
        positions_deg: Sequence[float],
        dwell_s,
        beamwidth_deg: float,
        pattern: str = "gaussian",
        steering_loss: bool = True,
    ) -> "Scan":
        """Electronically step-scanned array.

        ``positions_deg`` are beam directions relative to the array normal,
        visited in order and repeated; ``dwell_s`` is one dwell for all positions
        or one per position. With ``steering_loss`` the beam broadens as
        1/cos(theta) (the pattern is a function of sin(theta) - sin(theta_s)) and
        the two-way gain drops as cos^2(theta_s).
        """
        pos = tuple(float(p) for p in positions_deg)
        d = np.broadcast_to(np.asarray(dwell_s, dtype=float), (len(pos),))
        return cls(
            BeamPattern(beamwidth_deg, pattern),
            "electronic",
            positions_deg=pos,
            dwells_s=tuple(float(x) for x in d),
            steering_loss=steering_loss,
        )

    # ---- geometry --------------------------------------------------------
    @property
    def beamwidth_deg(self) -> float:
        return self.pattern.beamwidth_deg

    @property
    def rotation_rate_dps(self) -> float:
        """Rotation rate, degrees per second (mechanical)."""
        return 360.0 * self.rpm / 60.0

    @property
    def _sign(self) -> float:
        return 1.0 if self.direction == "cw" else -1.0

    @property
    def sector_width_deg(self) -> float:
        if self.mode == "electronic":
            return float(max(self.positions_deg) - min(self.positions_deg))
        if self.sector_deg is None:
            return 360.0
        return (self.sector_deg[1] - self.sector_deg[0]) % 360.0

    @property
    def scan_period(self) -> float:
        """Time of one scan: a full rotation, one sweep across the sector, or one electronic frame, s."""
        if self.mode == "electronic":
            return float(self._starts[-1])
        return self.sector_width_deg / self.rotation_rate_dps

    @property
    def time_on_target(self) -> float:
        """Time a rotating beam's one-way 3 dB width spends on a point, s."""
        if self.mode == "electronic":
            raise ValueError("time on target of a step scan is the dwell of the position(s) covering it")
        return self.beamwidth_deg / self.rotation_rate_dps

    def hits_per_scan(self, prf: float) -> float:
        """Pulses per scan inside the one-way 3 dB beamwidth: theta3 / omega x PRF (mechanical).

        For an electronic scan: the dwell (s) x PRF of a single position.
        """
        if self.mode == "electronic":
            return float(np.mean(self.dwells_s) * prf)
        return self.beamwidth_deg / self.rotation_rate_dps * prf

    def _sector_phase(self, t):
        """Offset from the sector's start edge (deg) and sweep number at time t (back-and-forth)."""
        w = self.sector_width_deg
        a = self.sector_deg[0]
        s0 = (self.start_deg - a) % 360.0
        if s0 > w:
            s0 = 0.0
        # unfold: phase runs 0..2w (out and back); cw starts going out
        ph0 = s0 if self.direction == "cw" else 2 * w - s0
        ph = ph0 + self.rotation_rate_dps * np.asarray(t, dtype=float)
        k = np.floor(ph / w)
        m = np.mod(ph, 2 * w)
        off = np.where(m < w, m, 2 * w - m)
        return off, k

    def pointing(self, t):
        """Beam direction (deg, wrapped to [-180, 180)) at time(s) ``t`` (s)."""
        t = np.asarray(t, dtype=float)
        if self.mode == "electronic":
            tm = np.mod(t, self.scan_period)
            i = np.clip(np.searchsorted(self._starts, tm, side="right") - 1, 0, len(self.positions_deg) - 1)
            return np.asarray(self.positions_deg, dtype=float)[i]
        if self.sector_deg is None:
            return wrap_deg(self.start_deg + self._sign * self.rotation_rate_dps * t)
        off, _ = self._sector_phase(t)
        return wrap_deg(self.sector_deg[0] + off)

    def scan_index(self, t) -> np.ndarray:
        """Number of complete scans (rotations / sweeps / frames) before time t."""
        t = np.asarray(t, dtype=float)
        if self.mode == "electronic" or self.sector_deg is None:
            return np.floor(t / self.scan_period + 1e-12).astype(int)
        _, k = self._sector_phase(t)
        _, k0 = self._sector_phase(0.0)
        return (k - k0).astype(int)

    def _beam_index(self, t) -> np.ndarray:
        tm = np.mod(np.asarray(t, dtype=float), self.scan_period)
        return np.clip(np.searchsorted(self._starts, tm, side="right") - 1, 0, len(self.positions_deg) - 1)

    def offset(self, t, azimuth_deg):
        """Angle between the beam axis at time(s) t and a direction, deg.

        Mechanical: ``azimuth - pointing`` wrapped. Electronic with
        ``steering_loss``: the equivalent offset in sine space,
        ``degrees(sin(az) - sin(pointing))``, which broadens the beam as 1/cos.
        """
        p = self.pointing(t)
        az = np.asarray(azimuth_deg, dtype=float)
        if self.mode == "electronic" and self.steering_loss:
            return np.degrees(np.sin(np.radians(az)) - np.sin(np.radians(p)))
        return wrap_deg(az - p)

    def gain(self, t, azimuth_deg):
        """Two-way *voltage* gain toward ``azimuth_deg`` at time(s) t (1 on the beam axis at broadside)."""
        g = self.pattern.two_way_voltage(self.offset(t, azimuth_deg))
        if self.mode == "electronic" and self.steering_loss:
            g = g * np.cos(np.radians(self.pointing(t)))
        return g

    # ---- dwell schedule --------------------------------------------------
    def dwells(
        self,
        wf,
        n_scans: int | None = None,
        duration: float | None = None,
        t_start: float = 0.0,
        frame_period: float | None = None,
    ) -> Iterator[Dwell]:
        """CPIs in time order, each tagged with its pointing angle and time.

        Mechanical: back-to-back CPIs of ``frame_period`` (default the waveform's
        dwell time). Electronic: as many whole CPIs as fit in each position's
        dwell. Stops after ``n_scans`` scans or ``duration`` seconds.
        """
        fp = float(frame_period or wf.dwell_time)
        if fp < wf.dwell_time * (1 - 1e-12):
            raise ValueError("frame_period is shorter than one CPI")
        if n_scans is None and duration is None:
            raise ValueError("give n_scans or duration")
        t_end = t_start + (duration if duration is not None else n_scans * self.scan_period)
        half = wf.dwell_time / 2
        k = 0
        if self.mode == "mechanical":
            n = int(math.floor((t_end - t_start - wf.dwell_time) / fp + 1e-9)) + 1
            for i in range(max(n, 0)):
                t0 = t_start + i * fp
                tm = t0 + half
                yield Dwell(i, t0, tm, float(self.pointing(tm)), int(self.scan_index(tm)))
            return
        frame = self.scan_period
        j0 = int(math.floor(t_start / frame))
        while True:
            base = j0 * frame
            for b, (p, d) in enumerate(zip(self.positions_deg, self.dwells_s)):
                n = int(math.floor(d / fp + 1e-9))
                if n == 0:
                    raise ValueError(f"dwell {d} s at position {b} is shorter than one CPI ({fp} s)")
                for c in range(n):
                    t0 = base + self._starts[b] + c * fp
                    if t0 < t_start - 1e-12:
                        continue
                    if t0 + wf.dwell_time > t_end + 1e-12:
                        return
                    yield Dwell(k, t0, t0 + half, float(p), j0, b)
                    k += 1
            j0 += 1

    def pulse_gains(self, wf, t0: float, azimuth_deg) -> np.ndarray:
        """Two-way voltage gain at every recorded repetition (row) of a CPI starting at t0.

        Shape ``(K, n_rows)`` for K azimuths. Electronic beams hold still during a
        CPI that fits in one dwell; mechanical beams move pulse by pulse.
        """
        t, _ = sample_times(wf, t0)
        tp = t[:, 0]
        az = np.atleast_1d(np.asarray(azimuth_deg, dtype=float))
        return np.asarray(self.gain(tp[None, :], az[:, None]), dtype=float)

    def cpi_gain(self, wf, t0: float, azimuth_deg: float, window="hann") -> float:
        """Coherent power gain of one CPI toward a direction: |sum w_p g_p|^2 / |sum w_p|^2.

        This is what the target's range-Doppler peak power is multiplied by
        (relative to a beam held on the target). ``window`` is the Doppler window
        name (as in PipelineSettings) or an array of weights.
        """
        from .processing import get_window

        g = self.pulse_gains(wf, t0, azimuth_deg)[0]
        n = g.shape[0]
        w = get_window(window, n)
        # the Doppler window is applied in stored-row order
        return float(abs(np.sum(w * g)) ** 2 / abs(np.sum(w)) ** 2)

    # ---- revisit timing --------------------------------------------------
    def illumination_times(self, azimuth_deg: float, t_start: float, t_end: float) -> np.ndarray:
        """Times in [t_start, t_end] at which the beam axis points at ``azimuth_deg``.

        Electronic: the middle of each dwell of the position with the largest gain
        toward that direction (only if it is within that position's beamwidth).
        """
        az = float(azimuth_deg)
        if self.mode == "electronic":
            gains = self.gain(np.asarray(self._starts[:-1]) + 1e-12, az)
            b = int(np.argmax(gains))
            if abs(float(self.offset(self._starts[b] + 1e-12, az))) > self.beamwidth_deg:
                return np.zeros(0)
            mid = self._starts[b] + self.dwells_s[b] / 2
            j = np.arange(
                math.floor((t_start - mid) / self.scan_period), math.ceil((t_end - mid) / self.scan_period) + 1
            )
            t = mid + j * self.scan_period
            return t[(t >= t_start) & (t <= t_end)]
        w = self.rotation_rate_dps
        if self.sector_deg is None:
            # solve start + sign w t = az + 360 k
            t1 = ((self._sign * (az - self.start_deg)) % 360.0) / w
            k = np.arange(math.floor((t_start - t1) / self.scan_period), math.ceil((t_end - t1) / self.scan_period) + 1)
            t = t1 + k * self.scan_period
            return t[(t >= t_start) & (t <= t_end)]
        # sector: phase ph(t) = ph0 + w t; az is reached at ph = x and 2W - x (mod 2W)
        wsec = self.sector_width_deg
        x = (az - self.sector_deg[0]) % 360.0
        if x > wsec:
            return np.zeros(0)
        s0 = (self.start_deg - self.sector_deg[0]) % 360.0
        ph0 = (s0 if s0 <= wsec else 0.0) if self.direction == "cw" else 2 * wsec - (s0 if s0 <= wsec else 0.0)
        out = []
        for target_ph in (x, 2 * wsec - x):
            t1 = (target_ph - ph0) / w
            per = 2 * wsec / w
            k = np.arange(math.floor((t_start - t1) / per), math.ceil((t_end - t1) / per) + 1)
            out.append(t1 + k * per)
        t = np.unique(np.round(np.concatenate(out), 12))
        return t[(t >= t_start) & (t <= t_end)]

    def next_illumination(self, azimuth_deg: float, t: float) -> float:
        """First time after ``t`` that the beam axis points at ``azimuth_deg`` (inf if never)."""
        ts = self.illumination_times(azimuth_deg, t + 1e-12, t + 2 * self.scan_period + 1e-9)
        return float(ts[0]) if len(ts) else math.inf

    def revisit_time(self, azimuth_deg: float | None = None) -> float:
        """Time between two looks at a direction, s (the tracker's update interval).

        Full rotation or electronic frame: the scan period. Sector scan: the
        looks alternate between two intervals; this returns the longer one for
        ``azimuth_deg`` (or the mean, one sweep, when no azimuth is given).
        """
        if self.mode == "electronic" or self.sector_deg is None or azimuth_deg is None:
            return self.scan_period
        x = (float(azimuth_deg) - self.sector_deg[0]) % 360.0
        w = self.sector_width_deg
        if x > w:
            return math.inf
        return max(2 * x, 2 * (w - x)) / self.rotation_rate_dps


# ===========================================================================
# simulator integration (through the effects hook)
# ===========================================================================


def _target_state(tgt, t: float):
    """(range, radial velocity, radial acceleration, azimuth, elevation) at time t."""
    s = tgt.at(t)
    acc = getattr(tgt, "acceleration", None)
    if acc is None or not hasattr(tgt, "range"):
        h = 1e-3
        acc = (tgt.at(t + h).velocity - tgt.at(t - h).velocity) / (2 * h)
    return s.range, s.velocity, float(acc), s.angle_deg, s.elevation_deg, s


@dataclass
class ScannedTargets:
    """Effect that renders targets with the scan's per-pulse two-way gain.

    Pass it in ``effects=[...]`` with an empty target list (``simulate_scan``
    does this for you). Each target's amplitude at beam peak is set by its
    ``snr_db`` (or its RCS with ``hardware``), exactly as for a plain target.
    For a mechanical scan the echo's arrival angle at the (rotating) array is
    the angle off the beam axis; for an electronic scan the array is fixed, so
    it is the target's own azimuth. Targets whose echo stays below
    ``min_amplitude`` (voltage, noise = 1; default 1e-4 = -80 dB per sample)
    for the whole CPI are skipped, which makes empty-sky CPIs fast.
    """

    scan: Scan
    targets: Sequence
    min_amplitude: float = 1e-4

    def scatterers(self, wf, t0, targets, hardware, rng):
        if not len(self.targets):
            return None
        tm = t0 + wf.dwell_time / 2
        rng_, vel, acc, az, el, amp = [], [], [], [], [], []
        for tgt in self.targets:
            r, v, a, a_deg, e_deg, s = _target_state(tgt, tm)
            if s.snr_db is not None:
                snr = 10 ** (s.snr_db / 10)
            elif hardware is None:
                raise ValueError("each target needs snr_db, or pass hardware= so SNR can be computed from rcs")
            else:
                snr = float(per_sample_snr(wf, hardware, s.rcs, tgt.at(t0).range))
            rng_.append(r)
            vel.append(v)
            acc.append(a)
            az.append(a_deg)
            el.append(e_deg)
            amp.append(math.sqrt(snr))
        az = np.asarray(az)
        gains = self.scan.pulse_gains(wf, t0, az)
        # skip echoes far outside the beam: amplitude x gain below min_amplitude (default -80 dB per sample)
        keep = np.max(np.abs(gains), axis=1) * np.asarray(amp) >= self.min_amplitude
        if not keep.any():
            return None
        arrive = az if self.scan.mode == "electronic" else np.asarray(self.scan.offset(tm, az))
        pick = lambda v: np.asarray(v)[keep]  # noqa: E731
        return Scatterers(
            pick(rng_),
            pick(vel),
            pick(arrive),
            pick(el),
            pick(amp),
            pulse_gain=gains[keep].astype(complex),
            acceleration=pick(acc),
        )


@dataclass
class ScannedEffect:
    """Wrap another effect (clutter, multipath, ...) so its scatterers get the scan's gain.

    The inner effect's ``scatterers`` are asked for with ``targets`` (the scene's
    targets, so a multipath effect can still build image targets); each
    scatterer's ``azimuth_deg`` is read as its world azimuth and its
    ``pulse_gain`` is multiplied by the two-way voltage gain toward it. An
    inner ``echo`` (a ready cube) cannot be modulated and is passed through.
    """

    scan: Scan
    inner: object
    targets: Sequence = ()

    def __post_init__(self):
        if hasattr(self.inner, "beam_deg"):  # 3-D shapes join echoes from nearly the same direction: say how nearly
            self.inner = replace(self.inner, beam_deg=self.scan.beamwidth_deg)

    def scatterers(self, wf, t0, targets, hardware, rng):
        f = getattr(self.inner, "scatterers", None)
        if f is None:
            return None
        sc = f(wf, t0, self.targets, hardware, rng)
        if sc is None or not len(sc):
            return sc
        g = self.scan.pulse_gains(wf, t0, sc.azimuth_deg).astype(complex)
        pg = g if sc.pulse_gain is None else sc.pulse_gain * g
        tm = t0 + wf.dwell_time / 2
        arrive = sc.azimuth_deg if self.scan.mode == "electronic" else np.asarray(self.scan.offset(tm, sc.azimuth_deg))
        return Scatterers(
            sc.range, sc.velocity, arrive, sc.elevation_deg, sc.amplitude, pg, sc.acceleration, sc.narrowband
        )

    def echo(self, wf, t0, targets, hardware, rng):
        pieces = getattr(self.inner, "pieces", None)
        if pieces is not None:  # an effect that redraws itself every few pulses: weight each piece
            out = np.zeros(wf.raw_shape, dtype=complex)
            tm = t0 + wf.dwell_time / 2
            for rows, sc in pieces(wf, t0, hardware):
                gain = self.scan.pulse_gains(wf, t0, sc.azimuth_deg).astype(complex)[:, rows]
                arrive = sc.azimuth_deg if self.scan.mode == "electronic" else np.asarray(self.scan.offset(tm, sc.azimuth_deg))
                part = Scatterers(sc.range, sc.velocity, arrive, sc.elevation_deg, sc.amplitude, gain)
                out[:, rows] = _render_scatterers(wf, part, only=rows)
            return out
        g = getattr(self.inner, "echo", None)
        if g is None:
            return np.zeros(wf.raw_shape, dtype=complex)
        return g(wf, t0, self.targets, hardware, rng)


@dataclass
class ScanFrame:
    """One simulated CPI of a scanning radar: its :class:`Dwell`, raw data and truth at mid-CPI."""

    dwell: Dwell
    raw: np.ndarray
    truth: list


def scan_effects(scan: Scan, targets: Sequence, effects: Sequence = ()) -> list:
    """The ``effects`` list that makes ``simulate_frame(wf, [], ...)`` a scanning radar."""
    return [ScannedTargets(scan, list(targets))] + [ScannedEffect(scan, e, list(targets)) for e in effects]


def simulate_scan(
    wf,
    scan: Scan,
    targets: Sequence,
    hardware=None,
    n_scans: int | None = None,
    duration: float | None = None,
    rng=None,
    effects: Sequence = (),
    noise: bool = True,
    t_start: float = 0.0,
    frame_period: float | None = None,
) -> Iterator[ScanFrame]:
    """Simulate a scanning radar CPI by CPI.

    Yields :class:`ScanFrame` objects in time order; ``truth`` holds each
    target's polar state at the CPI's middle (``tgt.at(t_mid)``), with
    ``angle_deg`` its true azimuth.
    """
    rng = np.random.default_rng(rng)
    eff = scan_effects(scan, targets, effects)
    for d in scan.dwells(wf, n_scans, duration, t_start, frame_period):
        raw = simulate_frame(wf, [], hardware, t0=d.t0, noise=noise, rng=rng, effects=eff)
        yield ScanFrame(d, raw, [tgt.at(d.t_mid) for tgt in targets])


# ===========================================================================
# plot extraction (detections of one beam passage -> one plot)
# ===========================================================================


@dataclass
class Plot:
    """One target report per beam passage.

    ``detection`` is a :class:`~radarbench.detection.Detection` whose
    ``angle_deg`` is the beam-split azimuth, ``range`` / ``velocity`` the
    combined estimates at time ``t``, with combined 1-sigma stds. ``hits`` is the
    number of CPIs that detected it; ``pointings`` / ``powers`` / ``times`` are
    those CPIs' beam directions, peak powers (linear) and mid-CPI times.
    """

    detection: Detection
    t: float
    hits: int
    pointings: np.ndarray
    powers: np.ndarray
    times: np.ndarray
    scan_index: int


@dataclass
class _Cluster:
    items: list = field(default_factory=list)  # (dwell, det)
    last_index: int = 0


class PlotExtractor:
    """Group a scanning radar's per-CPI detections into one plot per beam passage.

    A detection joins an open cluster if its range is within ``range_gate`` (m)
    and its velocity within ``velocity_gate`` (m/s) of the cluster's latest
    detection and the cluster was extended at most ``max_gap`` CPIs ago.
    Clusters not extended for longer are closed; those with at least
    ``min_hits`` detections become :class:`Plot` objects.

    ``azimuth_method``:

    * ``"centroid"``: power-weighted mean of the CPI pointings (beam-splitting);
    * ``"gaussian"``: least-squares parabola through ln(power) vs pointing, peak
      at -b / 2c (exact for a Gaussian beam without noise); falls back to the
      centroid with fewer than 3 hits or a parabola that does not open downward.

    The plot time is when the beam axis crossed that azimuth (interpolated from
    the CPIs' times), and range is moved to that time with the measured velocity.
    """

    def __init__(
        self,
        range_gate: float = 30.0,
        velocity_gate: float = 2.0,
        max_gap: int = 1,
        min_hits: int = 2,
        azimuth_method: str = "gaussian",
    ):
        if azimuth_method not in ("centroid", "gaussian"):
            raise ValueError("azimuth_method must be 'centroid' or 'gaussian'")
        self.range_gate, self.velocity_gate = range_gate, velocity_gate
        self.max_gap, self.min_hits = max_gap, min_hits
        self.azimuth_method = azimuth_method
        self._open: list[_Cluster] = []
        self._index = -1

    def add(self, dwell: Dwell, detections: Sequence[Detection]) -> list[Plot]:
        """Feed one CPI's detections; return plots of clusters that just closed."""
        self._index += 1
        idx = self._index
        taken = set()
        # extend clusters: best (closest-range) detection per cluster
        for cl in self._open:
            _, last = cl.items[-1]
            best, bd = None, math.inf
            for i, det in enumerate(detections):
                if i in taken:
                    continue
                dr, dv = abs(det.range - last.range), abs(det.velocity - last.velocity)
                if dr <= self.range_gate and dv <= self.velocity_gate and dr < bd:
                    best, bd = i, dr
            if best is not None:
                cl.items.append((dwell, detections[best]))
                cl.last_index = idx
                taken.add(best)
        for i, det in enumerate(detections):
            if i not in taken:
                self._open.append(_Cluster([(dwell, det)], idx))
        closed = [cl for cl in self._open if idx - cl.last_index > self.max_gap]
        self._open = [cl for cl in self._open if idx - cl.last_index <= self.max_gap]
        return [p for p in (self._make(cl) for cl in closed) if p is not None]

    def flush(self) -> list[Plot]:
        """Close every open cluster (end of data)."""
        out = [p for p in (self._make(cl) for cl in self._open) if p is not None]
        self._open = []
        return out

    def _make(self, cl: _Cluster) -> Plot | None:
        if len(cl.items) < self.min_hits:
            return None
        dw = [d for d, _ in cl.items]
        dets = [x for _, x in cl.items]
        p = np.array([d.pointing_deg for d in dw])
        p = p[0] + np.unwrap(np.radians(wrap_deg(p - p[0]))) * 180 / math.pi  # continuous across +-180
        t = np.array([d.t_mid for d in dw])
        pw = np.array([max(x.power, 1e-30) for x in dets])
        az = float(np.sum(pw * p) / np.sum(pw))
        if self.azimuth_method == "gaussian" and len(np.unique(p)) >= 3:
            c2, c1, _ = np.polyfit(p - az, np.log(pw), 2)
            if c2 < 0:
                peak = az - c1 / (2 * c2)
                if p.min() - 1.0 * np.ptp(p) <= peak <= p.max() + 1.0 * np.ptp(p):
                    az = float(peak)
        # time the beam crossed az: linear fit of time vs pointing (a mechanical sweep), else power-weighted mean
        if np.ptp(p) > 0 and len(p) >= 2:
            a1, a0 = np.polyfit(p, t, 1)
            t_plot = float(a0 + a1 * az)
            pad = _half_spacing(t)
            t_plot = min(max(t_plot, t.min() - pad), t.max() + pad)
        else:
            t_plot = float(np.sum(pw * t) / np.sum(pw))
        vs = np.array([x.velocity_std if x.velocity_std else 1.0 for x in dets])
        rs = np.array([x.range_std if x.range_std else 1.0 for x in dets])
        wv, wr = 1 / vs**2, 1 / rs**2
        v = float(np.sum(wv * [x.velocity for x in dets]) / np.sum(wv))
        r_t = np.array([x.range for x in dets]) + v * (t_plot - t)  # move each range to t_plot
        r = float(np.sum(wr * r_t) / np.sum(wr))
        best = dets[int(np.argmax(pw))]
        det = Detection(
            r,
            v,
            float(wrap_deg(az)),
            best.snr_db,
            best.power,
            best.range_bin,
            best.doppler_bin,
            best.elevation_deg,
            best.cfar_snr_db,
            float(1 / math.sqrt(np.sum(wv))),
            float(1 / math.sqrt(np.sum(wr))),
            None,
        )
        return Plot(det, t_plot, len(dets), wrap_deg(p), pw, t, int(dw[int(np.argmax(pw))].scan_index))


def _half_spacing(t: np.ndarray) -> float:
    """Half the CPI spacing of a cluster's times (how far a crossing time may lie outside them)."""
    return 0.5 * float(np.median(np.diff(t))) if len(t) > 1 else 0.0


# ===========================================================================
# tracker revisit timing
# ===========================================================================


class ScanTracker:
    """Feed a :class:`~radarbench.tracking.Tracker` from a scanning radar, one scan at a time.

    A frame-based tracker assumes every track is looked at in every frame. A
    scanning radar looks at each direction once per scan, at a *different time*
    for each direction. This adapter keeps a time per track and, for each scan:

    1. sorts the scan's plots by time and groups plots that are within
       ``window_deg`` of each other in azimuth;
    2. for each group, predicts only the tracks within ``window_deg`` of the
       group to the group's time and runs the tracker's normal gate / associate /
       update / birth step on that subset (so each track's update interval is
       its true revisit time);
    3. gives every remaining track whose direction the beam swept this scan a
       *miss* at the moment the beam passed it (:meth:`Scan.illumination_times`).

    So the tracker's M-of-N confirmation and miss counting work in *scans*.
    It uses the tracker's internal predict step (``Tracker._predict``).
    """

    def __init__(self, tracker, scan: Scan, window_deg: float | None = None):
        self.tracker = tracker
        self.scan = scan
        self.window_deg = 3.0 * scan.beamwidth_deg if window_deg is None else float(window_deg)
        self._t: dict[int, float] = {}

    def _run(self, subset, dets, t):
        tk = self.tracker
        others = [tr for tr in tk.tracks if tr not in subset]
        for tr in subset:
            tk._predict(tr, t - self._t.get(tr.id, t))
        tk.tracks = list(subset)
        tk._t = t
        tk.update(dets, t)
        for tr in tk.tracks:
            self._t[tr.id] = t
        tk.tracks = others + tk.tracks
        return tk.tracks

    def _az_at(self, tr, t):
        """Track's predicted azimuth at time t (straight-line extrapolation)."""
        if tr.kind != "xy":
            return float("nan")
        dt = t - self._t.get(tr.id, t)
        x, y = tr.state[0] + tr.state[2] * dt, tr.state[1] + tr.state[3] * dt
        return math.degrees(math.atan2(x, y))

    def process_scan(self, plots: Sequence[Plot], t_start: float, t_end: float) -> list:
        """Ingest one scan's plots (beam swept from t_start to t_end); return confirmed tracks."""
        plots = sorted(plots, key=lambda p: p.t)
        groups: list[list[Plot]] = []
        for p in plots:
            if (
                groups
                and abs(float(wrap_deg(p.detection.angle_deg - groups[-1][-1].detection.angle_deg))) <= self.window_deg
            ):
                groups[-1].append(p)
            else:
                groups.append([p])
        touched: set[int] = set()
        tk = self.tracker
        for g in groups:
            t = float(np.mean([p.t for p in g]))
            azs = [p.detection.angle_deg for p in g]
            subset = [
                tr
                for tr in tk.tracks
                if tr.id not in touched
                and tr.kind == "xy"
                and min(abs(float(wrap_deg(self._az_at(tr, t) - a))) for a in azs) <= self.window_deg
            ]
            before = {tr.id for tr in tk.tracks}
            self._run(subset, [p.detection for p in g], t)
            touched |= {tr.id for tr in subset} | ({tr.id for tr in tk.tracks} - before)
        # misses for tracks whose direction was swept but got no plot
        for tr in list(tk.tracks):
            if tr.id in touched or tr.kind != "xy":
                continue
            tm = 0.5 * (t_start + t_end)
            ts = self.scan.illumination_times(self._az_at(tr, tm), t_start, t_end)
            if len(ts) and tr in tk.tracks:
                self._run([tr], [], float(ts[0]))
        return tk.confirmed_tracks

    def track_time(self, track) -> float:
        """Time of a track's latest update, s."""
        return self._t.get(track.id, float("nan"))


# ===========================================================================
# PPI (plan-position indicator) image
# ===========================================================================


def polar_to_xy(range_m, azimuth_deg):
    """(x, y) of a point at a range and azimuth (x = R sin az to the east/right, y = R cos az north/ahead)."""
    a = np.radians(np.asarray(azimuth_deg, dtype=float))
    r = np.asarray(range_m, dtype=float)
    return r * np.sin(a), r * np.cos(a)


def ppi_image(
    polar: np.ndarray,
    azimuth_deg,
    range_axis,
    n_pixels: int = 512,
    max_range: float | None = None,
    max_gap_deg: float | None = None,
    fill: float = np.nan,
):
    """Resample range-azimuth data onto an x-y grid for plotting (a PPI display).

    ``polar`` is ``(n_az, n_range)`` (one row per beam position / CPI, e.g. the
    peak power over Doppler, in any units), ``azimuth_deg`` the pointing of each
    row, ``range_axis`` the range of each column. Each pixel takes the row with
    the nearest pointing and the column with the nearest range (nearest
    neighbour, so nothing is invented); pixels further than ``max_gap_deg``
    (default 1.5x the median row spacing) from any row, or beyond
    ``max_range``, get ``fill``.

    Returns ``(image, extent)`` with ``image[iy, ix]`` and
    ``extent = (xmin, xmax, ymin, ymax)`` for ``plt.imshow(image, origin="lower", extent=extent)``.
    """
    polar = np.asarray(polar, dtype=float)
    az = np.asarray(wrap_deg(azimuth_deg), dtype=float)
    rax = np.asarray(range_axis, dtype=float)
    if polar.shape != (len(az), len(rax)):
        raise ValueError(f"polar has shape {polar.shape}, expected ({len(az)}, {len(rax)})")
    rmax = float(rax[-1] if max_range is None else max_range)
    order = np.argsort(az)
    az_s, pol_s = az[order], polar[order]
    if max_gap_deg is None:
        d = np.diff(np.concatenate([az_s, [az_s[0] + 360.0]]))
        max_gap_deg = 1.5 * float(np.median(d)) if len(d) else 360.0
    ax = np.linspace(-rmax, rmax, n_pixels)
    x, y = np.meshgrid(ax, ax)
    r = np.hypot(x, y)
    a = np.degrees(np.arctan2(x, y))
    # nearest pointing on the circle
    i = np.searchsorted(az_s, a)
    i0, i1 = (i - 1) % len(az_s), i % len(az_s)
    d0 = np.abs(wrap_deg(a - az_s[i0]))
    d1 = np.abs(wrap_deg(a - az_s[i1]))
    ia = np.where(d0 <= d1, i0, i1)
    da = np.minimum(d0, d1)
    ir = np.clip(np.searchsorted(rax, r), 1, len(rax) - 1)
    ir = np.where(np.abs(rax[ir - 1] - r) <= np.abs(rax[ir] - r), ir - 1, ir)
    img = pol_s[ia, ir]
    img = np.where((r <= rmax) & (da <= max_gap_deg) & (r >= rax[0]), img, fill)
    step = ax[1] - ax[0] if n_pixels > 1 else 0.0
    return img, (ax[0] - step / 2, ax[-1] + step / 2, ax[0] - step / 2, ax[-1] + step / 2)
