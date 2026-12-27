"""Antenna patterns: how strongly a radar sends and hears in each direction.

First principles
----------------
An antenna squeezes its power into some directions at the expense of others. An echo is weighted twice: once by
the transmit antenna's gain toward the object and once by the receive antenna's gain toward where the echo
comes from. The gain straight ahead belongs in :class:`~radarbench.budget.RadarHardware`; an :class:`Antenna`
says how much is lost, in dB, away from it.

    ant = Antenna(azimuth=([-60, -30, 0, 30, 60], [-12, -3, 0, -3, -12]), elevation=([-15, 0, 15], [-10, 0, -10]))
    raw = rb.simulate_frame(radar, targets, hardware=hw, antenna=ant)

The two cuts are multiplied (added in dB), the usual assumption when only two cuts are measured.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _cut(table):
    if table is None:
        return None
    a, g = (np.asarray(x, dtype=float) for x in table)
    if a.ndim != 1 or a.shape != g.shape or len(a) < 2 or np.any(np.diff(a) <= 0):
        raise ValueError("a pattern is (angles, gains_db): two lists of the same length, angles rising")
    return a, g


@dataclass
class Antenna:
    """Gain relative to the peak, in dB, against angle in degrees.

    azimuth, elevation : ``(angles, gains_db)`` of the transmit antenna, or ``None`` for no loss. Between the
        angles given, dB values are interpolated; beyond them the gain is ``outside_db``.
    rx_azimuth, rx_elevation : the same for the receive antennas; the transmit pattern when left out.
    """

    azimuth: tuple | None = None
    elevation: tuple | None = None
    rx_azimuth: tuple | None = None
    rx_elevation: tuple | None = None
    outside_db: float = -60.0

    def __post_init__(self):
        both = self.rx_azimuth is None and self.rx_elevation is None
        self._tx = _cut(self.azimuth), _cut(self.elevation)
        self._rx = self._tx if both else (_cut(self.rx_azimuth), _cut(self.rx_elevation))

    @classmethod
    def beam(cls, azimuth_width_deg: float, elevation_width_deg: float) -> "Antenna":
        """Bell-shaped beam with these widths between its half-power (-3 dB) points, one way."""
        a = np.linspace(-90, 90, 361)
        cut = lambda w: (a, np.maximum(-12.04 * (a / w) ** 2, -60.0))  # noqa: E731
        return cls(cut(azimuth_width_deg), cut(elevation_width_deg))

    def gain_db(self, azimuth_deg, elevation_deg=0.0, receive: bool = False) -> np.ndarray:
        """One-way gain relative to the peak."""
        az, el = np.broadcast_arrays(np.asarray(azimuth_deg, dtype=float), np.asarray(elevation_deg, dtype=float))
        out = np.zeros(az.shape)
        for cut, x in zip(self._rx if receive else self._tx, (az, el)):
            if cut is not None:
                out = out + np.interp(x, *cut, left=self.outside_db, right=self.outside_db)
        return out

    def voltage(self, direction, receive: bool = False) -> np.ndarray:
        """One-way amplitude factor toward unit vectors ``direction`` (N, 3), x right, y ahead, z up."""
        d = np.asarray(direction, dtype=float)
        az, el = np.degrees(np.arctan2(d[:, 0], d[:, 1])), np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))
        return 10 ** (self.gain_db(az, el, receive) / 20)
